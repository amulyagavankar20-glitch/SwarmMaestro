import xml.etree.ElementTree as ET


def parse_tripinfo(path):
    tree = ET.parse(path)
    root = tree.getroot()
    rows = []
    for vehicle in root.iter("tripinfo"):
        rows.append(
            {
                "vehicle": vehicle.get("id"),
                "depart": float(vehicle.get("depart")),
                "arrival": float(vehicle.get("arrival")),
                "duration": float(vehicle.get("duration")),
                "route_length": float(vehicle.get("routeLength")),
                "waiting_time": float(vehicle.get("waitingTime")),
                "time_loss": float(vehicle.get("timeLoss")),
            }
        )
    return rows


def aggregate(rows):
    n = len(rows)
    if n == 0:
        return {
            "n_trips": 0,
            "mean_waiting_time": 0.0,
            "mean_time_loss": 0.0,
            "mean_duration": 0.0,
            "total_waiting_time": 0.0,
        }
    return {
        "n_trips": n,
        "mean_waiting_time": sum(r["waiting_time"] for r in rows) / n,
        "mean_time_loss": sum(r["time_loss"] for r in rows) / n,
        "mean_duration": sum(r["duration"] for r in rows) / n,
        "total_waiting_time": sum(r["waiting_time"] for r in rows),
    }