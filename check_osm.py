import urllib.request, urllib.parse, json

query = '[out:json][timeout:25]; ( way["building"](8.48478,76.92951,8.52526,76.97058); relation["building"](8.48478,76.92951,8.52526,76.97058); ); out count;'
data = urllib.parse.urlencode({'data': query}).encode()
req = urllib.request.Request('https://overpass-api.de/api/interpreter', data=data)
req.add_header('User-Agent', 'FloodAI-Digital-Twin/1.0')
with urllib.request.urlopen(req, timeout=20) as r:
    result = json.load(r)
print(json.dumps(result, indent=2))
