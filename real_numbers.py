import json
import statistics
from collections import defaultdict

r = json.load(open('results/results.json'))

# True unique key is domain+image_name
for x in r:
    x['uid'] = x['domain'] + '/' + x['image_name']

uids = set(x['uid'] for x in r)
print(f"True unique images: {len(uids)} (expect 50)")
from collections import Counter
uid_counts = Counter(x['uid'] for x in r)
bad = {k:v for k,v in uid_counts.items() if v != 15}
print(f"Images with wrong entry count: {bad if bad else 'none -- all clean'}")

modes = sorted(set(x['embedding_mode'] for x in r))
attacks = sorted(set(x['attack_type'] for x in r))
domains = sorted(set(x['domain'] for x in r))

print(f"\nModes: {modes}")
print(f"Attacks: {attacks}")
print(f"Domains: {domains}")

print("\n=== Detection Rate: mode x attack (all domains) ===")
for mode in modes:
    for attack in attacks:
        subset = [x for x in r if x['embedding_mode']==mode and x['attack_type']==attack]
        dr = [x['detection_rate'] for x in subset]
        print(f"  {mode} | {attack}: mean={statistics.mean(dr):.4f} std={statistics.stdev(dr):.4f} n={len(dr)}")

print("\n=== PSNR by mode (no attack only) ===")
for mode in modes:
    subset = [x for x in r if x['embedding_mode']==mode and x['attack_type']=='none' and x.get('psnr') is not None]
    if subset:
        psnr = [x['psnr'] for x in subset]
        print(f"  {mode}: mean={statistics.mean(psnr):.2f} min={min(psnr):.2f} max={max(psnr):.2f}")
    else:
        print(f"  {mode}: no psnr field found")

print("\n=== SSIM by mode (no attack only) ===")
for mode in modes:
    subset = [x for x in r if x['embedding_mode']==mode and x['attack_type']=='none' and x.get('ssim') is not None]
    if subset:
        ssim = [x['ssim'] for x in subset]
        print(f"  {mode}: mean={statistics.mean(ssim):.4f} min={min(ssim):.4f} max={max(ssim):.4f}")
    else:
        print(f"  {mode}: no ssim field found")

print("\n=== Detection Rate by domain x mode (no attack) ===")
for domain in domains:
    for mode in modes:
        subset = [x for x in r if x['domain']==domain and x['embedding_mode']==mode and x['attack_type']=='none']
        if subset:
            dr = [x['detection_rate'] for x in subset]
            print(f"  {domain} | {mode}: mean={statistics.mean(dr):.4f} n={len(dr)}")

print("\n=== hash_match rate by mode (no attack) ===")
for mode in modes:
    subset = [x for x in r if x['embedding_mode']==mode and x['attack_type']=='none']
    hm = [1 if x['hash_match'] else 0 for x in subset]
    print(f"  {mode}: {sum(hm)}/{len(hm)} = {statistics.mean(hm):.4f}")
