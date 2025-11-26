import struct, time, numpy as np, crcmod

# 🚀 OPTIMISATION 3.1B: Import torch pour GPU-aware functions
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

# 🚀 OPTIMISATION TYPE 2 & 3: Headers et CRC optimisés
from igtl_optimized_headers import IGTLOptimizedHeaders

# Instance globale pour réutilisation (initialisée une seule fois)
_IGTL_OPTIMIZER = IGTLOptimizedHeaders()

# Legacy CRC function (conservée pour compatibilité)
CRC64 = crcmod.mkCrcFun(0x142F0E1EBA9EA3693, rev=False, initCrc=0, xorOut=0)

def _igtl_nanosec_to_frac(nanosec: int) -> int:
    base = 1_000_000_000
    mask = 0x80000000
    r = 0
    while mask:
        base = (base + 1) >> 1
        if nanosec >= base:
            r |= mask
            nanosec -= base
        mask >>= 1
    return r


def build_igtl_image_from_gpu(
    volume_tensor_gpu: 'torch.Tensor',
    device_name: str = "US_VOLUME", 
    spacing: tuple[float, float, float] = (0.3, 0.3, 1.0),
    matrix_ijk_to_world: np.ndarray | None = None,
    world_coordinate_system: str = "lps",
    crc_enable: bool = False,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bytes:
    """
    🚀 OPTIMISATION 3.1B: Version GPU-aware de build_igtl_image
    
    Optimisations:
    - Conversion GPU→CPU contrôlée une seule fois
    - Évite conversions multiples tensor→numpy
    - Détection automatique du type torch.Tensor
    
    Args:
        volume_tensor_gpu: Tensor PyTorch (GPU ou CPU)
        device_name: Nom du device IGTLink (ex: "US_VOLUME")
        spacing: Espacement voxel (dx, dy, dz) en mm
        matrix_ijk_to_world: Matrice transformation 4x4 (optionnel)
        world_coordinate_system: "lps" ou "ras"
        crc_enable: Activer checksum CRC64
        origin: Origine du volume (x, y, z) en mm
    
    Returns:
        bytes: Message OpenIGTLink IMAGE complet
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch requis pour build_igtl_image_from_gpu")
    
    # 🚀 OPTIMISATION: Conversion GPU→CPU contrôlée et optimisée
    if torch.is_tensor(volume_tensor_gpu):
        # Conversion optimisée tensor→numpy
        volume_cpu = volume_tensor_gpu.detach().cpu().numpy()
    else:
        # Fallback si déjà numpy array
        volume_cpu = volume_tensor_gpu
    
    # Appel fonction existante avec paramètres complets
    return build_igtl_image(
        image=volume_cpu,
        device_name=device_name,
        spacing=spacing,
        matrix_ijk_to_world=matrix_ijk_to_world,
        world_coordinate_system=world_coordinate_system,
        crc_enable=crc_enable,
        origin=origin
    )


def build_igtl_image(
    image: np.ndarray,
    device_name: str = "Image",
    spacing: tuple[float, float, float] = (0.3, 0.3, 1.0),
    matrix_ijk_to_world: np.ndarray | None = None,
    world_coordinate_system: str = "lps",
    crc_enable: bool = False,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bytes:
    """Construit un message binaire OpenIGTLink 'IMAGE' compatible Slicer.
    
    Args:
        image: Image 2D, 3D ou 4D (numpy array)
        device_name: Nom du device IGTLink (ex: "Image", "US_VOLUME")
        spacing: Espacement voxel (dx, dy, dz) en mm
        matrix_ijk_to_world: Matrice transformation 4x4 (optionnel)
        world_coordinate_system: "lps" ou "ras"
        crc_enable: Activer checksum CRC64
        origin: Origine du volume (x, y, z) en mm pour volumes 3D
    
    Returns:
        bytes: Message OpenIGTLink IMAGE complet
    """
    # ───────────────────────────────
    # 1️⃣ Normalisation image (compatible pyigtl)
    # ───────────────────────────────
    img = np.ascontiguousarray(image)
    if img.ndim == 2:
        img = img[np.newaxis, ...]   # (1,H,W) -> (depth=1, height, width)
    
    # Détermination des dimensions selon le format pyigtl original
    image_dim = len(img.shape)
    num_components = 1
    
    if image_dim == 4:
        # Format pyigtl: (k, j, i, components) = (depth, height, width, components)
        image_size = np.array([img.shape[2], img.shape[1], img.shape[0]], dtype=np.uint16)  # [width, height, depth]
        num_components = img.shape[3]
    elif image_dim == 3:
        # Format pyigtl: (k, j, i) = (depth, height, width)
        image_size = np.array([img.shape[2], img.shape[1], img.shape[0]], dtype=np.uint16)  # [width, height, depth]
    elif image_dim == 2:
        # Format 2D -> convertir en 3D avec depth=1
        image_size = np.array([img.shape[1], img.shape[0], 1], dtype=np.uint16)  # [width, height, depth=1]
    elif image_dim == 1:
        # Format 1D -> convertir en 3D 
        image_size = np.array([img.shape[0], 1, 1], dtype=np.uint16)  # [width, height=1, depth=1]
    else:
        raise ValueError("Image dimension must be between 1 and 4")

    # Support différents types de données pour volumes 3D
    if img.dtype == np.float32:
        img = img.astype(np.float32, copy=False)
        igtl_scalar_type = 10  # float32
    elif img.dtype == np.float64:
        img = img.astype(np.float32, copy=False)  # Convertir en float32 pour IGTLink
        igtl_scalar_type = 10  # float32
    elif img.dtype == np.uint16:
        img = img.astype(np.uint16, copy=False)
        igtl_scalar_type = 4   # uint16
    else:
        img = img.astype(np.uint8, copy=False)
        igtl_scalar_type = 3   # uint8
    
    igtl_endianness = 2   # little
    igtl_coord = 2 if world_coordinate_system.lower() == "lps" else 1

    # ───────────────────────────────
    # 2️⃣ Matrice ijk->world (compatible pyigtl)
    # ───────────────────────────────
    if matrix_ijk_to_world is None:
        # Matrice d'identité avec spacing et origine pour volumes 3D
        matrix_ijk_to_world = np.eye(4, dtype=np.float32)
        # Appliquer le spacing sur les axes de direction
        matrix_ijk_to_world[0, 0] = spacing[0]  # direction x
        matrix_ijk_to_world[1, 1] = spacing[1]  # direction y  
        matrix_ijk_to_world[2, 2] = spacing[2]  # direction z
        # Appliquer l'origine pour volumes 3D (translation)
        matrix_ijk_to_world[0, 3] = origin[0]   # origine x
        matrix_ijk_to_world[1, 3] = origin[1]   # origine y
        matrix_ijk_to_world[2, 3] = origin[2]   # origine z
    else:
        matrix_ijk_to_world = np.asarray(matrix_ijk_to_world, dtype=np.float32)

    # Centre de l'image selon le protocole OpenIGTLink (comme pyigtl)
    image_center_ijk = np.array([
        (image_size[0] - 1) / 2.0,  # (width - 1) / 2
        (image_size[1] - 1) / 2.0,  # (height - 1) / 2  
        (image_size[2] - 1) / 2.0,  # (depth - 1) / 2
        1.0])
    image_center_world = matrix_ijk_to_world.dot(image_center_ijk)

    # ───────────────────────────────
    # 3️⃣ Construction du BODY (exactement comme pyigtl)
    # ───────────────────────────────
    body = bytearray()
    body += struct.pack(">H", 1)  # header version
    body += struct.pack(">B", num_components)
    body += struct.pack(">B", igtl_scalar_type)
    body += struct.pack(">B", igtl_endianness)
    body += struct.pack(">B", igtl_coord)
    body += struct.pack(">HHH", *image_size)  # [width, height, depth]

    # Matrice transform (12 floats) - exactement comme dans pyigtl
    body += struct.pack(
        ">ffffffffffff",
        *matrix_ijk_to_world[0:3, 0],   # tx, ty, tz (colonne 0)
        *matrix_ijk_to_world[0:3, 1],   # sx, sy, sz (colonne 1) 
        *matrix_ijk_to_world[0:3, 2],   # nx, ny, nz (colonne 2)
        *image_center_world[0:3],       # cx, cy, cz (position du centre)
    )

    # Subvolume info (exactement comme pyigtl)
    subvolume_size = image_size
    body += struct.pack(">HHHHHH", 
                        0, 0, 0,  # start index
                        subvolume_size[0], subvolume_size[1], subvolume_size[2])  # size

    # Données voxel (utiliser tobytes() comme pyigtl)
    body += img.tobytes()

    # ───────────────────────────────
    # 4️⃣ HEADER OpenIGTLink (58 bytes)
    # ───────────────────────────────
    timestamp = time.time()
    sec = int(timestamp)
    frac = _igtl_nanosec_to_frac(int((timestamp - sec) * 1e9))
    body_len = len(body)
    crc = CRC64(body) if crc_enable else 0

    # Device name correctement paddé à 20 bytes avec des zéros
    device_name_bytes = device_name.encode("utf-8")[:20]
    device_name_padded = device_name_bytes + b'\x00' * (20 - len(device_name_bytes))

    header = struct.pack(">H", 1)                              # Version (2 bytes)
    header += b"IMAGE" + b'\x00' * (12 - len(b"IMAGE"))       # Type (12 bytes, paddé)
    header += device_name_padded                               # Device name (20 bytes)
    header += struct.pack(">II", sec, frac)                   # Timestamp (8 bytes)
    header += struct.pack(">Q", body_len)                     # Body size (8 bytes)
    header += struct.pack(">Q", crc)                          # CRC (8 bytes)

    # ───────────────────────────────
    # 5️⃣ Assemblage final
    # ───────────────────────────────
    packet = header + body
    return packet


def build_igtl_transform(
    matrix: np.ndarray,
    device_name: str = "ProbeToTracker",
    crc_enable: bool = False,
) -> bytes:
    """Construit un message binaire OpenIGTLink 'TRANSFORM' compatible Slicer.
    
    Args:
        matrix: Matrice de transformation homogène 4x4 (numpy array float32)
        device_name: Nom du device pour le message IGTLink
        crc_enable: Active le calcul CRC64 (optionnel, False par défaut)
    
    Returns:
        bytes: Message TRANSFORM OpenIGTLink complet (header + body)
        
    Référence: http://openigtlink.org/protocols/v2_transform.html
    """
    # ───────────────────────────────
    # 1️⃣ Validation de la matrice
    # ───────────────────────────────
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (4, 4):
        raise ValueError(f"La matrice doit être 4x4, reçu: {matrix.shape}")
    
    # ───────────────────────────────
    # 2️⃣ Construction du BODY (48 bytes pour TRANSFORM)
    # Format OpenIGTLink TRANSFORM: 12 floats (3x3 rotation + 3 translation)
    # Ordre: R11, R21, R31, R12, R22, R32, R13, R23, R33, TX, TY, TZ
    # ───────────────────────────────
    body = struct.pack(
        ">ffffffffffff",
        matrix[0, 0],  # R11
        matrix[1, 0],  # R21
        matrix[2, 0],  # R31
        matrix[0, 1],  # R12
        matrix[1, 1],  # R22
        matrix[2, 1],  # R32
        matrix[0, 2],  # R13
        matrix[1, 2],  # R23
        matrix[2, 2],  # R33
        matrix[0, 3],  # TX
        matrix[1, 3],  # TY
        matrix[2, 3],  # TZ
    )
    
    # ───────────────────────────────
    # 3️⃣ Calcul du CRC si demandé
    # ───────────────────────────────
    body_len = len(body)
    crc = CRC64(body) if crc_enable else 0
    
    # ───────────────────────────────
    # 4️⃣ Construction du HEADER (58 bytes)
    # ───────────────────────────────
    timestamp = time.time()
    sec = int(timestamp)
    frac = _igtl_nanosec_to_frac(int((timestamp - sec) * 1e9))
    
    # Device name correctement paddé à 20 bytes
    device_name_bytes = device_name.encode("utf-8")[:20]
    device_name_padded = device_name_bytes + b'\x00' * (20 - len(device_name_bytes))
    
    header = struct.pack(">H", 1)                              # Version (2 bytes)
    header += b"TRANSFORM" + b'\x00' * (12 - len(b"TRANSFORM"))  # Type (12 bytes, paddé)
    header += device_name_padded                               # Device name (20 bytes)
    header += struct.pack(">II", sec, frac)                   # Timestamp (8 bytes)
    header += struct.pack(">Q", body_len)                     # Body size (8 bytes)
    header += struct.pack(">Q", crc)                          # CRC (8 bytes)
    
    # ───────────────────────────────
    # 5️⃣ Assemblage final
    # ───────────────────────────────
    packet = header + body
    return packet
