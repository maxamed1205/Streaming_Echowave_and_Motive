import socket, struct, time

MULTICAST_GROUP = "239.255.42.99"
PORT = 1511

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("", PORT))
mreq = struct.pack("4sl", socket.inet_aton(MULTICAST_GROUP), socket.INADDR_ANY)
sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)

print(f"📡 Écoute des paquets NatNet sur {MULTICAST_GROUP}:{PORT} ...")

def read_string(data, offset):
    s = b""
    while offset < len(data) and data[offset] != 0:
        s += bytes([data[offset]])
        offset += 1
    return s.decode(errors="ignore"), offset + 1

last_print = 0  # pour limiter l'affichage à 1 fois par seconde

while True:
    data, addr = sock.recvfrom(32768)
    if len(data) < 16:
        continue

    msg_id, pkt_size = struct.unpack_from("HH", data, 0)
    if msg_id != 7:
        continue

    now = time.time()
    if now - last_print < 1.0:  # attendre 1 seconde entre deux affichages
        continue
    last_print = now

    frame_number = struct.unpack_from("I", data, 4)[0]
    print(f"\n🧩 Frame {frame_number}, taille {pkt_size} octets")
    offset = 8

    # --- Marker sets ---
    n_marker_sets = struct.unpack_from("I", data, offset)[0]
    offset += 4
    for _ in range(n_marker_sets):
        name, offset = read_string(data, offset)
        n_markers = struct.unpack_from("I", data, offset)[0]
        offset += 4 + n_markers * 12
        print(f"  MarkerSet: {name} ({n_markers} markers)")

    # --- Unlabeled markers ---
    n_unlabeled = struct.unpack_from("I", data, offset)[0]
    offset += 4 + n_unlabeled * 12

    # --- Rigid bodies ---
    n_rigid = struct.unpack_from("I", data, offset)[0]
    offset += 4
    print(f"  🧱 {n_rigid} rigid bodies détectés")

    for i in range(n_rigid):
        try:
            rb_id = struct.unpack_from("I", data, offset)[0]
            x, y, z = struct.unpack_from("fff", data, offset + 4)
            qx, qy, qz, qw = struct.unpack_from("ffff", data, offset + 16)
            offset += 32  # ID + pos + rot

            # Lire prudemment n_rb_markers
            n_rb_markers = 0
            if offset + 4 <= len(data):
                n_rb_markers = struct.unpack_from("I", data, offset)[0]

            # Si la valeur est absurde, on corrige
            if n_rb_markers > 50 or offset + 4 + n_rb_markers * 12 > len(data):
                # on ne spam plus ici, juste ignore
                n_rb_markers = 0
            else:
                offset += 4 + n_rb_markers * 12  # positions
                offset += n_rb_markers * 4 * 2  # IDs + sizes (optionnel)

            # mean error
            if offset + 4 <= len(data):
                mean_error = struct.unpack_from("f", data, offset)[0]
                offset += 4
            else:
                mean_error = 0.0

            # params (flags)
            params = 0
            if offset + 2 <= len(data):
                params = struct.unpack_from("H", data, offset)[0]
                offset += 2

            tracking_valid = (params & 0x01) != 0

            print(f"    ▶ ID={rb_id} Pos=({x:.2f}, {y:.2f}, {z:.2f}) "
                  f"Rot=({qx:.2f},{qy:.2f},{qz:.2f},{qw:.2f}) "
                  f"err={mean_error:.3f} valid={tracking_valid}")

        except struct.error as e:
            print(f"    ❌ Erreur lecture RB {i}: {e}")
            break
