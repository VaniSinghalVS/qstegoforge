import json
from collections import defaultdict
import statistics

r = json.load(open('results/results.json'))

# 1. Integrity check
print(f"Total entries: {len(r)}")
images = [x['image_name'] for x in r]
print(f"Unique images: {len(set(images))} (expect 50)")
from collections import Counter
image_counts = Counter(images)
bad = {k:v for k,v in image_counts.items() if v != 15}
print(f"Images with wrong entry count (expect 15 each): {bad if bad else 'none'}")

# 2. Per-mode, per-attack detection rate and PSNR/SSIM
modes = sorted(set(x['mode'] for x in r))
attacks = sorted(set(x['attack'] for x in r))
domains = sorted(set(x.get('domain', 'unknown') for x in r))

print(f"\nModes: {modes}")
print(f"Attacks: {attacks}")
print(f"Domains: {domains}")

print("\n--- Detection Rate by mode x attack ---")
for mode in modes:
    for attack in attacks:
        subset = [x for x in r if x['mode']==mode and x['attack']==attack]
        dr = [x['detection_rate'] for x in subset]
        print(f"  {mode} | {attack}: mean={statistics.mean(dr):.4f} n={len(dr)}")

print("\n--- PSNR by mode (no_attack only) ---")
for mode in modes:
    subset = [x for x in r if x['mode']==mode and x['attack']=='none' and x.get('psnr') is not None]
    if subset:
        psnr = [x['psnr'] for x in subset]
        print(f"  {mode}: mean={statistics.mean(psnr):.2f} min={min(psnr):.2f} max={max(psnr):.2f}")

print("\n--- SSIM by mode (no_attack only) ---")
for mode in modes:
    subset = [x for x in r if x['mode']==mode and x['attack']=='none' and x.get('ssim') is not None]
    if subset:
        ssim = [x['ssim'] for x in subset]
        print(f"  {mode}: mean={statistics.mean(ssim):.4f} min={min(ssim):.4f} max={max(ssim):.4f}")

print("\n--- Detection Rate by domain x mode (no_attack) ---")
for domain in domains:
    for mode in modes:
        subset = [x for x in r if x.get('domain')==domain and x['mode']==mode and x['attack']=='none']
        if subset:
            dr = [x['detection_rate'] for x in subset]
            print(f"  {domain} | {mode}: mean={statistics.mean(dr):.4f} n={len(dr)}")

print("\n--- hash_match rate by mode (no_attack) ---")
for mode in modes:
    subset = [x for x in r if x['mode']==mode and x['attack']=='none' and 'hash_match' in x]
    if subset:
        hm = [1 if x['hash_match'] else 0 for x in subset]
        print(f"  {mode}: {sum(hm)}/{len(hm)} = {statistics.mean(hm):.4f}")