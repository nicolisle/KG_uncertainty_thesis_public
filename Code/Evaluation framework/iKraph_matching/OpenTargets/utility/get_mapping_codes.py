import requests

url = "https://www.ebi.ac.uk/unichem/api/v1/sources"
r = requests.get(url)
r.raise_for_status()

data = r.json()
sources = data["sources"]

src_map = {s["sourceID"]: s["nameLabel"] for s in sources}

print(src_map)