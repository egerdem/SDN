import numpy as np
import pyroomacoustics as pra
from copy import deepcopy
import sys
import os
import json
import hashlib
import re
from pathlib import Path

_script_dir = Path(__file__).resolve().parent
sdnpy_dir = _script_dir / 'SDN-Simplest_Hybrid_HO-SDN' / 'SDNPy'  # directory that contains `src/`

if not (sdnpy_dir / 'src').is_dir():
    raise ImportError(f"Expected SDNPy/src at {sdnpy_dir}, but it wasn't found.")

# Make `src` importable
sys.path.insert(0, str(sdnpy_dir))

from src import Simulation_HO_SDN_centroid as sim_HO_SDN_centroid
from src import Geometry as geom
from src import Signal as sig
from src import Source as src
from src import Microphone as mic
from sdn_core import DelayNetwork
from archive.sdn_base import calculate_sdn_base_rir
from scipy.signal import find_peaks

"""
Caching of basis functions is OPTIONAL and controlled by USE_BASIS_DISK_CACHE.

By default, disk caching is DISABLED so that quick experiments (e.g. via main.py)
do not accidentally reuse basis functions across different rooms/configurations.

Optimisation scripts that benefit from persistent caching should call
`enable_basis_disk_cache()` explicitly.
"""

# In-memory cache for basis functions
_BASIS_CACHE = {}

# Flag controlling on-disk cache usage
USE_BASIS_DISK_CACHE = False

# Cache directory for persistence across runs (used only if USE_BASIS_DISK_CACHE)
_CACHE_DIR = os.path.join(_script_dir, "results", "basis_cache")

def _hash_cache_key(cache_key):
    """Create a stable hash for a cache key."""
    serializable_key = list(cache_key)
    return hashlib.sha1(json.dumps(serializable_key).encode()).hexdigest()

def _cache_filename_for_key(cache_key, cache_label=None):
    """Return filename for a given cache key (include label for readability)."""
    key_hash = _hash_cache_key(cache_key)
    if cache_label:
        safe_label = re.sub(r'[^A-Za-z0-9_-]', '_', cache_label)
        filename = f"basis_{safe_label}_{key_hash[:10]}.pkl"
    else:
        filename = f"basis_{key_hash}.pkl"
    return os.path.join(_CACHE_DIR, filename)

def _load_basis_cache():
    """Load basis function cache from disk."""
    global _BASIS_CACHE, USE_BASIS_DISK_CACHE
    if not USE_BASIS_DISK_CACHE:
        return
    _BASIS_CACHE = {}
    if not os.path.isdir(_CACHE_DIR):
        return
    import pickle
    count = 0
    for fname in os.listdir(_CACHE_DIR):
        if not fname.endswith(".pkl"):
            continue
        path = os.path.join(_CACHE_DIR, fname)
        try:
            with open(path, 'rb') as f:
                payload = pickle.load(f)
            cache_key = tuple(payload['cache_key'])
            _BASIS_CACHE[cache_key] = payload['basis']
            count += 1
        except Exception as e:
            print(f"  [Cache] Warning: Could not load basis file {fname}: {e}")
    if count > 0:
        print(f"  [Cache] Loaded {count} cached basis function sets from disk")

def _save_basis_cache_entry(cache_key, basis, cache_label=None):
    """Persist a single basis entry to disk."""
    if not USE_BASIS_DISK_CACHE:
        return
    try:
        import pickle
        os.makedirs(_CACHE_DIR, exist_ok=True)
        payload = {
            'cache_key': list(cache_key),
            'basis': basis,
        }
        filename = _cache_filename_for_key(cache_key, cache_label)
        with open(filename, 'wb') as f:
            pickle.dump(payload, f)
    except Exception as e:
        print(f"  [Cache] Warning: Could not save basis file: {e}")

def enable_basis_disk_cache():
    """
    Enable on-disk caching of basis functions.

    Call this ONLY from long-running optimisation scripts where many evaluations
    for the same geometry are expected. Quick single-run tests (e.g. main.py)
    should NOT call this to avoid confusing cross-run reuse.
    """
    global USE_BASIS_DISK_CACHE
    if not USE_BASIS_DISK_CACHE:
        USE_BASIS_DISK_CACHE = True
        _load_basis_cache()

def rir_normalisation(rirs_dict, room, Fs, normalize_to_first_impulse=True):
    """
    Normalize RIRs either to maximum absolute value or to first impulse.
    
    Args:
        rirs_dict (dict or np.ndarray): Dictionary of RIRs to normalize or a single RIR array
        room: Room object containing source and receiver positions
        Fs: Sampling frequency
        normalize_to_first_impulse (bool): If True, normalize to direct sound value
                                         If False, normalize to maximum absolute value
    
    Returns:
        dict or np.ndarray: Dictionary of normalized RIRs or a single normalized RIR
    """
    normalized_rirs = {}

    # Check if input is a single RIR array
    if isinstance(rirs_dict, np.ndarray):
        rirs_dict = {'single_rir': rirs_dict}  # Convert to dict for uniform processing
        # print("Input is a single RIR array, converting to dictionary format.")

    if normalize_to_first_impulse:
        # print("Normalizing to direct- first impulse")
        # Calculate theoretical direct sound arrival time
        direct_distance = room.micPos.getDistance(room.source.srcPos)
        direct_time = direct_distance / 343.0  # speed of sound in m/s
        direct_sample = int(direct_time * Fs)

        # Use a small window around the theoretical arrival time to find the peak
        window_size = 20  # samples
        for label, rir in rirs_dict.items():
            end_idx = direct_sample + window_size
            window = rir[:end_idx]
            max_in_window_idx = np.argmax(np.abs(window))
            normalized_rirs[label] = rir / abs(rir[max_in_window_idx])
    else:
        print("Normalizing to maximum absolute value")
        # Normalize to maximum absolute value
        for label, rir in rirs_dict.items():
            normalized_rirs[label] = rir / np.max(np.abs(rir))
            
    return normalized_rirs

def pad_zeros_to_rir(rir, num_samples):
    if len(rir) < num_samples:
        # Pad with zeros to reach num_samples
        rir = np.pad(rir, (0, num_samples - len(rir)))
    else:
        # Truncate if longer
        rir = rir[:num_samples]
    return rir

def calculate_pra_rir(room_parameters, duration, Fs, use_rand_ism=False, max_rand_disp=0.1, max_order=100, air_absorption=False):
    """
    Calculate RIR using PRA (PyRoomAcoustics) with ISM.
    
    Args:
        room_params (dict): Room parameters including dimensions and absorption
        source_pos (tuple): Source position (x, y, z)
        mic_pos (tuple): Microphone position (x, y, z)
        duration (float): Duration of RIR in seconds
        Fs (int): Sampling frequency
        max_order (int): Maximum reflection order for ISM
        
    Returns:
        tuple: (normalized RIR, room object)
    """
    # Room dimensions for PRA
    room_dim = np.array([room_parameters['width'], room_parameters['depth'], room_parameters['height']])
    
    if room_parameters.get('air') is None:
        pra_room = pra.ShoeBox(room_dim, fs=Fs,
                                materials=pra.Material(energy_absorption = room_parameters['absorption']),
                                max_order=max_order,
                                air_absorption=air_absorption, ray_tracing=False,use_rand_ism=use_rand_ism, max_rand_disp=max_rand_disp)
    else:
        print("air absorption True")
        pra_room = pra.ShoeBox(room_dim, fs=Fs,
                                materials=pra.Material(energy_absorption=room_parameters['absorption']),
                                max_order=max_order,
                                temperature=room_parameters['air']['temperature'],
                                humidity=room_parameters['air']['humidity'], air_absorption=air_absorption)
    pra_room.set_sound_speed(343)
    
    # Add source and receiver
    # Setup room for ISM with PRA package
    source_loc = np.array([room_parameters['source x'], room_parameters['source y'], room_parameters['source z']])
    mic_loc = np.array([room_parameters['mic x'], room_parameters['mic y'], room_parameters['mic z']])

    pra_room.add_source(source_loc).add_microphone(mic_loc)
    
    # Compute RIR
    pra_room.compute_rir()
    pra_rir = pra_room.rir[0][0]
    
    # Process the RIR
    global_delay = pra.constants.get("frac_delay_length") // 2
    pra_rir = pra_rir[global_delay:]  # Shift left by removing the initial delay
    pra_rir = np.pad(pra_rir, (0, global_delay))  # Pad with zeros at the end to maintain length

    num_samples = int(Fs * duration)
    rir = pad_zeros_to_rir(pra_rir, num_samples)
    
    # Normalize
    # rir = rir / np.max(np.abs(rir))
    
    # Generate label based on configuration
    if use_rand_ism and max_rand_disp == 0.1:
        label = 'ISM-pra-rand10'
    elif use_rand_ism == False:
        label = 'ISM'
    else:
        label = 'ISM-pra'
    
    # Add air absorption suffix if enabled
    if air_absorption:
        label += '-air'
    
    return rir, label

def calculate_rimpy_rir(room_parameters, duration, Fs, reflection_sign, tw_fractional_delay_length=0, randDist=0.0, rand_seed=None):
    """
    Calculate RIR using rimPy ISM.
    
    Args:
        room_params (dict): Room parameters including dimensions and absorption
        source_pos (tuple): Source position (x, y, z)
        mic_pos (tuple): Microphone position (x, y, z)
        duration (float): Duration of RIR in seconds
        Fs (int): Sampling frequency
        reflection_sign (int): 1 for positive reflection coefficients, -1 for negative
        randDist (float): Random displacement in meters (0.0 for standard ISM, 0.1 for ±10cm)
        rand_seed (int): Random seed for reproducibility (only used if randDist > 0)
        
    Returns:
        tuple: (normalized RIR, room object)
    """
    # SDNPy path is already added at module level, but ensure it's available
    from rimPypack import rimPy as rimpy
    
    # Set random seed for reproducibility if using randomization
    if randDist > 0 and rand_seed is not None:
        np.random.seed(rand_seed)
        print(f"  [rimPy] Using random seed {rand_seed} for reproducible rand10")

    # Room dimensions for rimPy
    room_dim = np.array([room_parameters['width'], room_parameters['height'], room_parameters['depth']])
    
    # Add source and receiver
    source_loc = np.array([room_parameters['source x'],
                            room_parameters['source z'],
                            room_parameters['source y']])
    mic_loc = np.array([room_parameters['mic x'],
                            room_parameters['mic z'],
                            room_parameters['mic y']])
    
    # Calculate RIR duration in seconds
    rirDuration = duration
    
    # Set reflection coefficients
    reflection = room_parameters['reflection']
    if reflection_sign < 0 and randDist == 0.1:
        label = 'ISM (rimpy-neg10)'
        reflection = -reflection

    elif reflection_sign < 0:
        label = 'ISM (rimpy-neg)'
        reflection = -reflection

    elif reflection_sign > 0 and randDist == 0.1:
        label = 'ISM (rimpy-pos10)'
    else:
        label = 'ISM-(rimpy-pos)'

    # Run rimPy calculation
    beta = reflection * np.ones((2, 3))
    h_rimpy = rimpy.rimPy(
        micPos=mic_loc,
        sourcePos=source_loc,
        roomDim=room_dim,
        beta=beta,
        rirDuration=rirDuration,  # duration divided by 2 for faster computation
        fs=Fs,
        randDist=randDist,  # 0.1 --- 0.0 for standard image source method
        tw=tw_fractional_delay_length,  # =0 for no fractional delay
        fc=None,
        c=343
    )

    rimpy_rir = h_rimpy[:, 0]
    # rimpy_rir = rimpy_rir / np.max(np.abs(rimpy_rir))

    return rimpy_rir, label

def calculate_sdn_rir(room_parameters, test_name, room, duration, Fs, config):
    """
    Calculate RIR using SDN (Scattering Delay Network).
    
    Args:
        room_params (dict): Room parameters including dimensions and absorption
        source_pos (tuple): Source position (x, y, z)
        mic_pos (tuple): Microphone position (x, y, z)
        duration (float): Duration of RIR in seconds
        Fs (int): Sampling frequency
        config (dict): Configuration for SDN
        
    Returns:
        tuple: (normalized RIR, room object)
    """
    print(f"📊 STANDARD SDN METHOD: {test_name}")
    
    # Create room object
    # print("Running", test_name, "with:")
    if 'absorption' in config:
    # Override absorption
        room_parameters['absorption'] = config['absorption']
        room_parameters['reflection'] = np.sqrt(1 - config['absorption'])
    room.wallAttenuation = [room_parameters['reflection']] * 6

    flags = config.get('flags', {})
    # Create SDN instance with configured flags
    sdn = DelayNetwork(room, Fs=Fs, label=config['label'], **flags)

    # Calculate RIR
    rir = sdn.calculate_rir(duration)
    
    # Normalize
    # rir = rir / np.max(np.abs(rir))

    # Check if this is a default configuration (no flags)
    is_default = len(config.get('flags', {})) == 0

    # Store result with optional info
    if is_default:
        label = 'SDN-Original'
    else:
        label = test_name

    if 'info' in config and config['info']:  # Only add info if not empty
        label += f': {config["info"]}'
    
    return sdn, rir, label, is_default

def calculate_sdn_rir_fast(room_parameters, test_name, room, duration, Fs, config):
    """
    Calculate RIR using FAST SDN (Analytic Reconstruction).
    Uses caching to store Basis Functions (R(0) and R(1)-R(0)).
    
    Handles both source-side and mic-side fast computation:
    - Source side: 'source_weighting' (scalar) or 'node_weighting_vector' (6-element vector)
      Controlled by config['use_fast_method'] = True (legacy)
    - Mic side: 'mic_weighting' (scalar) or 'collection_vector' (5-element vector)
      Controlled by config['use_fast_mic_method'] = True (new)
    
    Args:
        Same as calculate_sdn_rir
        config: Can include 'use_fast_method' or 'use_fast_mic_method' flags
    """
    global _BASIS_CACHE
    
    flags = config.get('flags', {})
    cache_label = config.get('cache_label')
    
    # Check which fast mode to use (backward compatible with existing configs)
    use_fast_method = config.get('use_fast_method', False)  # Source-side (legacy)
    use_fast_mic_method = config.get('use_fast_mic_method', False)  # Mic-side (new)
    
    # Sanity check: can't use both fast modes simultaneously
    if use_fast_method and use_fast_mic_method:
        raise ValueError("Cannot use both use_fast_method and use_fast_mic_method simultaneously")
    
    # Determine which side we're optimizing
    if use_fast_mic_method:
        # MIC-SIDE FAST MODE
        is_vector_mode = 'mic_weighting_vector' in flags
        
        if is_vector_mode:
            mode_key = "mic_vector"
            requested_c = flags.get('mic_weighting_vector')
            # Ensure it's a list/array of 6 floats (one per wall, generates [c, cn, cn, cn, cn] pattern)
            if not isinstance(requested_c, (list, np.ndarray)) or len(requested_c) != 6:
                assert False, f"Fast SDN Mic Vector mode requires list of 6 coefficients (mic_weighting_vector). Got {requested_c}."
        else:
            mode_key = "mic_scalar"
            requested_c = flags.get('mic_weighting', 1.0)
        
        # Cache key for mic-side mode
        # CRITICAL: Must include source_weighting! Different c values need different basis functions.
        source_weighting = flags.get('source_weighting', 1.0)
        cache_key = (
            room_parameters['width'], room_parameters['depth'], room_parameters['height'],
            round(room.source.srcPos.x, 3), round(room.source.srcPos.y, 3), round(room.source.srcPos.z, 3),
            round(room.micPos.x, 3), round(room.micPos.y, 3), round(room.micPos.z, 3),
            Fs, duration, room_parameters.get('absorption'), mode_key,
            True,  # specular_mic_pickup must be True for mic-side
            round(source_weighting, 4),  # CRITICAL: Include source_weighting for mic-side!
        )

        # The mic-side basis is built on top of the source injection, so a random
        # dominant-direction map changes it. Appended ONLY when the flag is on, so
        # existing (specular) mic cache entries keep their original keys.
        if flags.get('specular_source_injection_random'):
            cache_key = cache_key + ('randinj', flags.get('random_injection_seed'))
        
    else:
        # SOURCE-SIDE FAST MODE (original behavior)
        is_vector_mode = 'node_weighting_vector' in flags
        
        if is_vector_mode:
            mode_key = "vector"
            requested_c = flags.get('node_weighting_vector')
            # Ensure it's a list/array of 6 floats
            if not isinstance(requested_c, (list, np.ndarray)) or len(requested_c) != 6:
                 assert False, f"Fast SDN Vector mode requires list of 6 coefficients. Got {requested_c}. Fallback to scalar 1.0"
                 
        else:
            mode_key = "scalar"
            requested_c = flags.get('source_weighting')

        # Get mic weighting flags for cache key (if not present, use defaults)
        specular_mic_pickup = flags.get('specular_mic_pickup', False)
        mic_weighting = flags.get('mic_weighting', 1.0) if specular_mic_pickup else None

        # Construct Cache Key for SOURCE-SIDE mode (Geometry + Absorption + Duration + Mode + Mic flags)
        # NOTE: Do NOT include source_weighting here - we're varying it! 
        # Basis functions are computed with c=0 and c=1, then reconstructed for any c.
        # BUT do include mic_weighting if present (fixed aspect of geometry).
        cache_key = (
            room_parameters['width'], room_parameters['depth'], room_parameters['height'],
            round(room.source.srcPos.x, 3), round(room.source.srcPos.y, 3), round(room.source.srcPos.z, 3),
            round(room.micPos.x, 3), round(room.micPos.y, 3), round(room.micPos.z, 3),
            Fs, duration, room_parameters.get('absorption'), mode_key,
            specular_mic_pickup,  # Add mic pickup flag to cache key
            round(mic_weighting, 4) if mic_weighting is not None else None,  # Add mic weighting to cache key
        )

        # Random dominant-target injection uses a different basis than specular selection.
        # Appended ONLY when the flag is on, so keys for existing (specular) runs are
        # byte-identical and previously cached basis functions remain valid.
        if flags.get('specular_source_injection_random'):
            cache_key = cache_key + ('randinj', flags.get('random_injection_seed'))
    
    # ========================================================================
    # MIC-SIDE FAST MODE
    # ========================================================================
    if use_fast_mic_method:
        print(f"🚀 MIC-SIDE FAST METHOD ACTIVE: {test_name}")
        
        # --- MIC VECTOR MODE (mic_weighting_vector: 6-element per-wall pattern) ---
        if is_vector_mode:
            if cache_key in _BASIS_CACHE:
                print("  ✓ [FastSDN-MicVec] Using Cached Basis Functions")
                rir_base, rir_slopes = _BASIS_CACHE[cache_key]
            else:
                print("  ⚙️  [FastSDN-MicVec] Cache Miss - Pre-computing 7 Basis Functions...")
                
                # 1. Baseline (mic_weighting_vector = [0,0,0,0,0,0])
                cfg_base = deepcopy(config)
                cfg_base['flags']['mic_weighting_vector'] = [0.0] * 6
                cfg_base['label'] = "MicBasis_0"
                
                _, rir_base, _, _ = calculate_sdn_rir(room_parameters, "MicBasis0", room, duration, Fs, cfg_base)
                
                rir_slopes = []
                num_walls = 6  # mic_weighting_vector has 6 elements (one per wall)
                
                # 2. Wall Slopes (One wall c=1, others c=0)
                for i in range(num_walls):
                    # Activate wall i
                    c_vec = [0.0] * num_walls
                    c_vec[i] = 1.0
                    
                    cfg_i = deepcopy(config)
                    cfg_i['flags']['mic_weighting_vector'] = c_vec
                    cfg_i['label'] = f"MicBasis_{i+1}"
                    
                    _, rir_i, _, _ = calculate_sdn_rir(room_parameters, f"MicBasis{i+1}", room, duration, Fs, cfg_i)
                    
                    # Slope for wall i = R(e_i) - R(0)
                    slope_i = rir_i - rir_base
                    rir_slopes.append(slope_i)
                
                rir_slopes = np.array(rir_slopes)
                _BASIS_CACHE[cache_key] = (rir_base, rir_slopes)
                _save_basis_cache_entry(cache_key, (rir_base, rir_slopes), cache_label)
                
            # Reconstruction: R(mic_vec) = R(0) + sum(mic_vec_i * Slope_i)
            weighted_slopes = np.tensordot(requested_c, rir_slopes, axes=([0], [0]))
            rir = rir_base + weighted_slopes
            label = f'SDN-FAST-MicVec-{test_name}'
            if 'info' in config:
                label += f': {config["info"]}'
        
        # --- MIC SCALAR MODE (mic_weighting) ---
        else:
            if cache_key in _BASIS_CACHE:
                print("  ✓ [FastSDN-MicScalar] Using Cached Basis Functions")
                rir_base, rir_shape = _BASIS_CACHE[cache_key]
            else:
                print("  ⚙️  [FastSDN-MicScalar] Cache Miss - Pre-computing 2 Basis Functions...")
                
                # Basis 1: mic_weighting=0
                cfg_0 = deepcopy(config)
                cfg_0['flags']['mic_weighting'] = 0.0
                cfg_0['label'] = "MicBasis_0"
                
                # Basis 2: mic_weighting=1
                cfg_1 = deepcopy(config)
                cfg_1['flags']['mic_weighting'] = 1.0
                cfg_1['label'] = "MicBasis_1"
                
                _, rir_0, _, _ = calculate_sdn_rir(room_parameters, "MicBasis0", room, duration, Fs, cfg_0)
                _, rir_1, _, _ = calculate_sdn_rir(room_parameters, "MicBasis1", room, duration, Fs, cfg_1)
                
                rir_shape = rir_1 - rir_0
                
                _BASIS_CACHE[cache_key] = (rir_0, rir_shape)
                _save_basis_cache_entry(cache_key, (rir_0, rir_shape), cache_label)
                rir_base = rir_0
                
            # Reconstruction: R(mic_w) = R(0) + mic_w * (R(1) - R(0))
            rir = rir_base + (requested_c * rir_shape)
            label = f"SDN-FAST-Mic-{test_name}: mic_w={requested_c}"
    
    # ========================================================================
    # SOURCE-SIDE FAST MODE (original behavior)
    # ========================================================================
    else:
        if use_fast_method:
            print(f"🚀 SOURCE-SIDE FAST METHOD ACTIVE: {test_name}")
        
        # --- VECTOR MODE (Optimisation Wall C) ---
        if is_vector_mode:
            if cache_key in _BASIS_CACHE:
                # print("  ✓ [FastSDN-Vector] Using Cached Basis Functions")
                rir_base, rir_slopes = _BASIS_CACHE[cache_key]
            else:
                print("  ⚙️  [FastSDN-Vector] Cache Miss - Pre-computing 7 Basis Functions...")
                
                # 1. Baseline (All c=0)
                cfg_base = deepcopy(config)
                
                cfg_base['flags']['node_weighting_vector'] = [0.0] * 6
                
                _, rir_base, _, _ = calculate_sdn_rir(room_parameters, test_name, room, duration, Fs, cfg_base)
                
                rir_slopes = []
                num_walls = 6
                
                # 2. Wall Slopes (One c=1, others c=0)
                for i in range(num_walls):
                    # Activate wall i
                    c_vec = [0.0] * num_walls
                    c_vec[i] = 1.0
                    
                    cfg_i = deepcopy(config)
                    cfg_i['flags']['node_weighting_vector'] = c_vec
                    cfg_i['label'] = f"Basis_{i}"
                    
                    _, rir_i, _, _ = calculate_sdn_rir(room_parameters, f"Basis{i}", room, duration, Fs, cfg_i)
                    
                    # Slope for wall i = R(e_i) - R(0)
                    slope_i = rir_i - rir_base
                    rir_slopes.append(slope_i)
                
                rir_slopes = np.array(rir_slopes)
                _BASIS_CACHE[cache_key] = (rir_base, rir_slopes)
                _save_basis_cache_entry(cache_key, (rir_base, rir_slopes), cache_label)
                
            # Reconstruction: R(c) = R(0) + sum(c_i * Slope_i)
            # Use tensordot for weighted sum of arrays
            weighted_slopes = np.tensordot(requested_c, rir_slopes, axes=([0], [0]))
            rir = rir_base + weighted_slopes
            label = f'SDN-FAST-Vec-{test_name}'
            if 'info' in config:
                label += f': {config["info"]}'

        # --- SCALAR MODE (Uniform C) ---
        else:
            if cache_key in _BASIS_CACHE:
                print("  ✓ [FastSDN-Scalar] Using Cached Basis Functions")
                rir_base, rir_shape = _BASIS_CACHE[cache_key]
            else:
                print("  ⚙️  [FastSDN-Scalar] Cache Miss - Pre-computing 2 Basis Functions...")
                
                # Basis 1: c=0
                cfg_0 = deepcopy(config)
                cfg_0['flags']['source_weighting'] = 0.0
                cfg_0['label'] = "Basis_0"
                
                # Basis 2: c=1
                cfg_1 = deepcopy(config)
                cfg_1['flags']['source_weighting'] = 1.0
                cfg_1['label'] = "Basis_1"
                
                _, rir_0, _, _ = calculate_sdn_rir(room_parameters, "Basis0", room, duration, Fs, cfg_0)
                _, rir_1, _, _ = calculate_sdn_rir(room_parameters, "Basis1", room, duration, Fs, cfg_1)
                
                rir_shape = rir_1 - rir_0
                
                _BASIS_CACHE[cache_key] = (rir_0, rir_shape)
                _save_basis_cache_entry(cache_key, (rir_0, rir_shape), cache_label)
                rir_base = rir_0
                
            # Reconstruction: R(c) = R(0) + c * (R(1) - R(0))
            rir = rir_base + (requested_c * rir_shape)
            label = f"SDN-FAST-{test_name}: c={requested_c}"
    
    return None, rir, label, False

def calculate_ho_sdn_rir(room_parameters, Fs, duration, source_signal='dirac', order=None):
    import geometry
    """
    Calculate RIR using HO-SDN (Higher-Order Scattering Delay Network).
    
    Args:
        room_params (dict): Room parameters including dimensions and absorption
        room (Room): Room object with source and microphone positions
        Fs (int): Sampling frequency
        duration (float): Duration of RIR in seconds
        source_signal (str): Type of source signal ('dirac' or 'gaussian')
        order (int): Order of HO-SDN (2 or 3)
        
    Returns:
        tuple: (normalized RIR, label)
    """

    label = f'HO-SDN N={order}'
    num_samples = int(Fs * duration)

    # Create room object
    ho_room = geom.Room()
    ho_room.shape = geom.Cuboid(room_parameters['width'], room_parameters['height'], room_parameters['depth'])
    ho_room.wallFilters = [None] * 6
    ho_room.wallAttenuation = [room_parameters['reflection']] * 6

    # Create signal based on source_signal parameter
    if source_signal == 'gaussian':
        signal_data = geometry.Source.generate_signal('gaussian', num_samples)['signal']
    else:  # Default to dirac
        signal_data = geometry.Source.generate_signal('dirac', num_samples)['signal']
    
    ho_signal = sig.Signal(Fs, signal_data)
    # Create source and mic objects
    ho_source = src.Source(geom.Point(room_parameters['source x'],
                                        room_parameters['source z'],
                                        room_parameters['source y']), #their notation is !!!! ....
                             ho_signal)
    ho_mic = mic.Microphone(geom.Point(room_parameters['mic x'],
                                        room_parameters['mic z'],
                                        room_parameters['mic y']))
    
    # Fixed parameters for HO-SDN
    ho_params = {
        'order': order,
        'connection': 'full',
        'node selection': 'all',
        'matrix': 'isotropic',
        'skeleton extras': 0
    }
    
    # Create simulation
    simulate_mod = sim_HO_SDN_centroid.Simulation(deepcopy(ho_room), ho_source, ho_mic, None, num_samples, ho_params['order'],
                                ho_params['connection'],
                                room_parameters.get('air'),
                                ho_params['skeleton extras'],
                                ho_params['matrix'])
    
    # Run simulation
    rir_ho_sdn, _, _ = simulate_mod.run() # multiAudio, sdnKickIn
    rir_ho_sdn = pad_zeros_to_rir(rir_ho_sdn, num_samples)

    # Normalize
    # rir_ho_sdn = rir_ho_sdn / np.max(np.abs(rir_ho_sdn))

    
    return rir_ho_sdn, label
