from pathlib import Path
import json,urllib.request,urllib.error,hashlib
secret=(Path.home()/'.thunder/point4d-yb6rivht/api-token').read_text().strip()
def request(path):
 req=urllib.request.Request('https://api.thundercompute.com:8443/v1'+path,headers={'Authorization':'Bearer '+secret,'Accept':'application/json','Content-Type':'application/json','User-Agent':'point4d-validation/1.0'})
 try:
  with urllib.request.urlopen(req,timeout=20) as r:return json.load(r)
 except urllib.error.HTTPError as e:
  print(json.dumps({'status':e.code,'error_body':e.read(1200).decode(errors='replace')}));raise SystemExit(2)
instances=request('/instances/list')
snapshots=request('/snapshots/list')
print(json.dumps({'instance_listing_authenticated':True,'snapshot_listing_authenticated':True,'instance_ids':list(instances) if isinstance(instances,dict) else [x.get('id') for x in instances],'snapshot_count':len(snapshots),'token_value_printed':False},indent=2))
