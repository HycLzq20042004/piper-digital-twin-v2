"""PiPER v1 UDP feedback. Distances are total finger opening in metres."""

MIRROR = (-1, 1, 1, -1, 1, -1)
PORTS = {"left": 8301, "right": 8302}
CAMERAS = ("overview", "head", "left_wrist", "right_wrist")


def valid_packet(packet, sources):
    if not isinstance(packet, dict) or packet.get("v") != 1 or packet.get("source") not in sources:
        return False
    joints = packet.get("joints_rad")
    opening = packet.get("gripper_opening_m")
    return (
        type(packet.get("seq")) is int
        and packet["seq"] >= 0
        and isinstance(joints, list)
        and len(joints) == 6
        and all(type(x) in (int, float) and -10 <= x <= 10 for x in joints)
        and type(opening) in (int, float)
        and 0 <= opening <= 0.08
    )
