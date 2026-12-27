
import os
import math
import requests

from dotenv import load_dotenv


load_dotenv()


# ==========================================
# API CONFIGURATION
# ==========================================

ORS_API_KEY = os.getenv("ORS_API_KEY")

ORS_ROUTE_URL = (
    "https://api.openrouteservice.org/v2/directions/foot-walking/geojson"
)

OSRM_ROUTE_URL = (
    "https://router.project-osrm.org/route/v1/foot"
)

NOMINATIM_URL = (
    "https://nominatim.openstreetmap.org/search"
)

PHOTON_URL = (
    "https://photon.komoot.io/api"
)

OVERPASS_URLS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]


class NavigationService:

    # ==========================================
    # DISTANCE CALCULATION
    # ==========================================

    @staticmethod
    def calculate_distance(lat1, lon1, lat2, lon2):
        radius = 6371000

        p1 = math.radians(lat1)
        p2 = math.radians(lat2)

        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)

        a = (
            math.sin(dp / 2) ** 2
            + math.cos(p1)
            * math.cos(p2)
            * math.sin(dl / 2) ** 2
        )

        return 2 * radius * math.atan2(
            math.sqrt(a),
            math.sqrt(1 - a)
        )

    # ==========================================
    # SEARCH PLACE / ADDRESS
    # ==========================================

    def _search_photon(
        self,
        query: str,
        latitude: float | None = None,
        longitude: float | None = None,
    ):
        params = {
            "q": query,
            "limit": 20,
        }
        if latitude is not None and longitude is not None:
            params["lat"] = latitude
            params["lon"] = longitude

        response = requests.get(
            PHOTON_URL,
            params=params,
            headers={
                "User-Agent": "NaviSight/1.0 (educational accessibility project)"
            },
            timeout=(8, 15),
        )
        response.raise_for_status()

        results = []
        for feature in response.json().get("features", []):
            props = feature.get("properties", {})
            coords = feature.get("geometry", {}).get("coordinates", [])
            if len(coords) < 2:
                continue
            country_code = (props.get("countrycode") or "").lower()
            if country_code and country_code != "id":
                continue

            lon, lat = float(coords[0]), float(coords[1])
            name = props.get("name") or props.get("street") or "Lokasi"
            address = ", ".join(filter(None, [
                props.get("street"),
                props.get("district") or props.get("locality"),
                props.get("city") or props.get("county"),
                props.get("state"),
            ]))
            item = {
                "name": name,
                "address": address,
                "latitude": lat,
                "longitude": lon,
                "category": props.get("osm_value", "place"),
            }
            if latitude is not None and longitude is not None:
                item["distance"] = round(self.calculate_distance(latitude, longitude, lat, lon))
            results.append(item)
        return results

    def _search_nominatim(
        self,
        query: str,
        latitude: float | None = None,
        longitude: float | None = None,
    ):
        params = {
            "q": query,
            "format": "jsonv2",
            "limit": 20,
            "addressdetails": 1,
            "countrycodes": "id",
            "accept-language": "id",
        }

        if latitude is not None and longitude is not None:
            offset = 0.25
            params["viewbox"] = ",".join([
                str(longitude - offset),
                str(latitude + offset),
                str(longitude + offset),
                str(latitude - offset),
            ])
            params["bounded"] = 1

        response = requests.get(
            NOMINATIM_URL,
            params=params,
            headers={
                "User-Agent": (
                    "NaviSight/1.0 "
                    "(educational accessibility project)"
                )
            },
            timeout=(8, 15),
        )
        response.raise_for_status()
        raw_items = response.json()

        # If bounded local search returns nothing, fall back to wider Indonesia search.
        if not raw_items and params.get("bounded") == 1:
            params["bounded"] = 0
            response = requests.get(
                NOMINATIM_URL,
                params=params,
                headers={
                    "User-Agent": (
                        "NaviSight/1.0 "
                        "(educational accessibility project)"
                    )
                },
                timeout=(8, 15),
            )
            response.raise_for_status()
            raw_items = response.json()

        results = []
        for item in raw_items:
            lat = float(item["lat"])
            lon = float(item["lon"])
            entry = {
                "name": (
                    item.get("name")
                    or item.get("display_name", "Lokasi")
                ),
                "address": item.get("display_name", ""),
                "latitude": lat,
                "longitude": lon,
                "category": item.get("type", "place"),
            }
            if latitude is not None and longitude is not None:
                entry["distance"] = round(self.calculate_distance(latitude, longitude, lat, lon))
            results.append(entry)
        return results

    def search_places(
        self,
        query: str,
        latitude: float | None = None,
        longitude: float | None = None,
    ):
        clean_query = (query or "").strip()
        if len(clean_query) < 2:
            raise ValueError(
                "Masukkan nama tempat minimal 2 karakter."
            )

        if latitude is not None and not -90 <= latitude <= 90:
            raise ValueError("Latitude tidak valid.")

        if longitude is not None and not -180 <= longitude <= 180:
            raise ValueError("Longitude tidak valid.")

        combined = []
        last_error = None

        for provider_name, fn in (
            ("Photon", self._search_photon),
            ("Nominatim", self._search_nominatim),
        ):
            try:
                combined.extend(fn(clean_query, latitude, longitude))
            except Exception as error:
                last_error = error
                print(f"[NaviSight] {provider_name} gagal: {error}")

        if not combined and last_error is not None:
            raise last_error

        # Deduplicate results that refer to the same location (~50m).
        unique_results = []
        for item in combined:
            is_dup = any(
                self.calculate_distance(
                    item["latitude"], item["longitude"],
                    existing["latitude"], existing["longitude"],
                ) < 50
                for existing in unique_results
            )
            if not is_dup:
                unique_results.append(item)

        if latitude is not None and longitude is not None:
            unique_results.sort(key=lambda item: item.get("distance", float("inf")))

        return unique_results[:10]

    # ==========================================
    # SEARCH NEARBY HOSPITALS
    # ==========================================

    def search_nearby_hospitals(
        self,
        latitude: float,
        longitude: float,
        radius: int = 10000,
    ):

        if not -90 <= latitude <= 90:
            raise ValueError("Latitude tidak valid.")

        if not -180 <= longitude <= 180:
            raise ValueError("Longitude tidak valid.")

        if not 100 <= radius <= 50000:
            raise ValueError("Radius pencarian tidak valid.")

        query = f"""
        [out:json][timeout:20];
        (
          nwr(around:{radius},{latitude},{longitude})
            ["amenity"="hospital"];

          nwr(around:{radius},{latitude},{longitude})
            ["healthcare"="hospital"];
        );
        out center tags;
        """

        elements = []
        last_error = None

        # Coba server Overpass satu per satu.
        for url in OVERPASS_URLS:

            try:

                print(
                    f"[NaviSight] Mencoba Overpass: {url}"
                )

                response = requests.post(
                    url,
                    data={
                        "data": query
                    },
                    headers={
                        "User-Agent": (
                            "NaviSight/1.0 "
                            "(accessibility project)"
                        )
                    },
                    timeout=(10, 30),
                )

                response.raise_for_status()

                data = response.json()

                if data.get("remark"):
                    raise RuntimeError(data["remark"])

                elements = data.get("elements", [])

                print(
                    "[NaviSight] Overpass berhasil. "
                    f"Ditemukan {len(elements)} data."
                )

                break

            except requests.RequestException as error:

                last_error = error

                print(
                    f"[NaviSight] Server Overpass gagal: {error}"
                )

            except (ValueError, RuntimeError) as error:

                last_error = error

                print(
                    f"[NaviSight] Respons Overpass tidak valid: {error}"
                )

        else:

            raise RuntimeError(
                "Semua server Overpass gagal. "
                f"Error terakhir: {last_error}"
            )

        results = []

        for item in elements:

            tags = item.get("tags", {})

            if item["type"] == "node":

                lat = item.get("lat")
                lon = item.get("lon")

            else:

                center = item.get("center", {})

                lat = center.get("lat")
                lon = center.get("lon")

            if lat is None or lon is None:
                continue

            lat = float(lat)
            lon = float(lon)

            distance = self.calculate_distance(
                latitude,
                longitude,
                lat,
                lon,
            )

            address = ", ".join(filter(None, [
                tags.get("addr:street"),
                tags.get("addr:suburb"),
                tags.get("addr:city"),
                tags.get("addr:district"),
            ]))

            results.append({
                "name": tags.get(
                    "name",
                    "Rumah Sakit"
                ),
                "address": address,
                "latitude": lat,
                "longitude": lon,
                "distance": round(distance),
                "distance_km": round(distance / 1000, 2),
                "category": "hospital",
            })

        results.sort(
            key=lambda item: item["distance"]
        )

        return results

    # ==========================================
    # WALKING ROUTE - ORS WITH OSRM FALLBACK
    # ==========================================

    @staticmethod
    def _format_osrm_instruction(maneuver: dict, street_name: str) -> str:
        m_type = (maneuver.get("type") or "").lower()
        modifier = (maneuver.get("modifier") or "").lower()
        road = f" ke {street_name}" if street_name else ""

        modifier_map = {
            "left": "kiri",
            "sharp left": "tajam ke kiri",
            "slight left": "sedikit ke kiri",
            "right": "kanan",
            "sharp right": "tajam ke kanan",
            "slight right": "sedikit ke kanan",
            "straight": "lurus",
            "uturn": "putar balik",
        }
        dir_id = modifier_map.get(modifier, "")

        if m_type == "depart":
            return f"Mulai berjalan{road}."
        if m_type == "arrive":
            return "Anda telah tiba di tujuan."
        if m_type in ("turn", "end of road", "fork", "on ramp", "off ramp", "new name"):
            if dir_id == "lurus":
                return f"Lanjutkan lurus{road}."
            if dir_id:
                return f"Belok {dir_id}{road}."
        if m_type == "roundabout":
            return f"Masuk bundaran dan lanjutkan{road}."
        return f"Lanjutkan perjalanan{road}."

    def _get_osrm_route(
        self,
        start_latitude: float,
        start_longitude: float,
        destination_latitude: float,
        destination_longitude: float,
    ):
        url = (
            f"{OSRM_ROUTE_URL}/"
            f"{start_longitude},{start_latitude};"
            f"{destination_longitude},{destination_latitude}"
        )
        response = requests.get(
            url,
            params={
                "overview": "full",
                "geometries": "geojson",
                "steps": "true",
            },
            headers={"User-Agent": "NaviSight/1.0 (educational accessibility project)"},
            timeout=(8, 15),
        )
        response.raise_for_status()
        data = response.json()
        routes = data.get("routes", [])
        if not routes:
            raise ValueError("OSRM tidak menemukan rute.")

        route = routes[0]
        route_coordinates = route.get("geometry", {}).get("coordinates", [])
        if len(route_coordinates) < 2:
            raise ValueError("Koordinat rute OSRM terlalu pendek.")

        steps = []
        coord_idx = 0
        for leg in route.get("legs", []):
            for step in leg.get("steps", []):
                step_coords = step.get("geometry", {}).get("coordinates", [])
                start_idx = min(coord_idx, len(route_coordinates) - 1)
                end_idx = min(start_idx + max(1, len(step_coords) - 1), len(route_coordinates) - 1)
                coord_idx = end_idx

                instruction = self._format_osrm_instruction(
                    step.get("maneuver", {}),
                    step.get("name", ""),
                )
                steps.append({
                    "instruction": instruction,
                    "instruction_id": instruction,
                    "distance": float(step.get("distance") or 0),
                    "duration": float(step.get("duration") or 0),
                    "type": step.get("maneuver", {}).get("type"),
                    "name": step.get("name", ""),
                    "way_points": [start_idx, end_idx],
                })

        if not steps:
            raise ValueError("OSRM tidak mengembalikan instruksi perjalanan.")

        return {
            "coordinates": route_coordinates,
            "distance": float(route.get("distance") or 0),
            "duration": float(route.get("duration") or 0),
            "steps": steps,
        }

    def _get_ors_route(
        self,
        start_latitude: float,
        start_longitude: float,
        destination_latitude: float,
        destination_longitude: float,
    ):
        if not ORS_API_KEY:
            raise ValueError("ORS_API_KEY belum dikonfigurasi di file .env.")

        coordinates = [
            [start_longitude, start_latitude],
            [destination_longitude, destination_latitude],
        ]
        payload = {
            "coordinates": coordinates,
            "instructions": True,
            "language": "id",
            "units": "m",
        }

        response = requests.post(
            ORS_ROUTE_URL,
            json=payload,
            headers={
                "Authorization": ORS_API_KEY,
                "Content-Type": "application/json",
            },
            timeout=(8, 15),
        )
        response.raise_for_status()
        data = response.json()
        features = data.get("features", [])
        if not features:
            raise ValueError("Rute tidak ditemukan.")

        feature = features[0]
        geometry = feature.get("geometry", {})
        properties = feature.get("properties", {})
        summary = properties.get("summary", {})
        segments = properties.get("segments", [])

        steps = []
        for segment in segments:
            for step in segment.get("steps", []):
                way_points = step.get("way_points", [0, 0])
                if (
                    not isinstance(way_points, list)
                    or len(way_points) != 2
                    or not all(isinstance(value, int) for value in way_points)
                ):
                    way_points = [0, 0]

                steps.append({
                    "instruction": step.get("instruction") or "Lanjutkan perjalanan.",
                    "instruction_id": step.get("instruction"),
                    "distance": float(step.get("distance") or 0),
                    "duration": float(step.get("duration") or 0),
                    "type": step.get("type"),
                    "name": step.get("name", ""),
                    "way_points": way_points,
                })

        route_coordinates = geometry.get("coordinates", [])
        if not isinstance(route_coordinates, list) or len(route_coordinates) < 2:
            raise ValueError("Geometri rute tidak valid atau terlalu pendek.")

        for coordinate in route_coordinates:
            if (
                not isinstance(coordinate, list)
                or len(coordinate) < 2
                or not all(isinstance(value, (int, float)) for value in coordinate[:2])
            ):
                raise ValueError("Koordinat rute dari penyedia tidak valid.")

        if not steps:
            raise ValueError("Penyedia rute tidak mengembalikan instruksi perjalanan.")

        return {
            "coordinates": route_coordinates,
            "distance": float(summary.get("distance") or 0),
            "duration": float(summary.get("duration") or 0),
            "steps": steps,
        }

    def get_walking_route(
        self,
        start_latitude: float,
        start_longitude: float,
        destination_latitude: float,
        destination_longitude: float,
    ):
        straight_distance = self.calculate_distance(
            start_latitude,
            start_longitude,
            destination_latitude,
            destination_longitude,
        )
        if straight_distance > 100_000:
            raise ValueError(
                f"Jarak tujuan terlalu jauh ({straight_distance / 1000:.1f} km) untuk rute jalan kaki (maksimal 100 km)."
            )

        last_error = None
        for provider_name, fn in (
            ("OpenRouteService", self._get_ors_route),
            ("OSRM", self._get_osrm_route),
        ):
            try:
                return fn(
                    start_latitude,
                    start_longitude,
                    destination_latitude,
                    destination_longitude,
                )
            except Exception as error:
                last_error = error
                print(f"[NaviSight] {provider_name} route gagal: {error}")

        raise RuntimeError(f"Gagal menghitung rute dari semua penyedia: {last_error}")
