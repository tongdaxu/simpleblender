"""Inspect one patch, or visualize the spatial footprint of one source snippet."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    p.add_argument('--grid', type=int, default=16)
    p.add_argument('--patch', nargs=2, type=int, metavar=('ROW','COL'))
    p.add_argument('--snippet', type=int)
    p.add_argument('--top', type=int, default=15)
    args = p.parse_args()
    d, g = args.directory, args.grid
    meta = json.loads((d/'provenance.json').read_text())
    with np.load(d/'patch_attribution.npz') as z:
        W = z[f'patch_to_snippet_{g}']
        V = z[f'patch_to_object_{g}']
    if args.patch is not None:
        y,x = args.patch
        if not (0 <= y < g and 0 <= x < g):
            p.error('patch coordinates out of range')
        k = y*g+x
        for j in np.argsort(-V[k]):
            if V[k,j] > 0:
                print(f"object {meta['objects'][j]['name']}: {V[k,j]:.3f}")
        print('\nCode snippets (coverage, not exclusive shares):')
        for j in np.argsort(-W[k])[:args.top]:
            if W[k,j] <= 0: break
            s = meta['snippets'][j]
            print(f"\nSnippet {j} | lines {s['start_line']}-{s['end_line']} | weight {W[k,j]:.3f}\n{s['source']}")
    if args.snippet is not None:
        from PIL import Image
        j = args.snippet
        if not 0 <= j < W.shape[1]: p.error('snippet out of range')
        rgb = np.asarray(Image.open(d/'render.png').convert('RGB'), dtype=np.float32)
        h,w = rgb.shape[:2]
        mask = np.zeros((h,w), np.float32)
        for y in range(g):
            for x in range(g):
                mask[y*h//g:(y+1)*h//g,x*w//g:(x+1)*w//g] = W[y*g+x,j]
        alpha = np.clip(mask,0,1)[...,None]*.65
        overlay = rgb*(1-alpha)+np.array([255,50,30])*alpha
        out = d/f'snippet_{j}_grid_{g}.png'
        Image.fromarray(overlay.astype(np.uint8)).save(out)
        print(out)
    if args.patch is None and args.snippet is None:
        print(f'{W.shape[0]} patches, {W.shape[1]} snippets, {V.shape[1]} objects')
        for s in meta['snippets']:
            print(f"{s['id']:4d}: lines {s['start_line']}-{s['end_line']}  {s['source'].strip().splitlines()[0]}")

if __name__ == '__main__':
    main()
