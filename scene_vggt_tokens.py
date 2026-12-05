"""Reserve Qwen visual slots for VGGT's 16 x 16 patches and one camera token."""
from itertools import groupby

VGGT_GRID = 16


def expand_image_tokens(encoded, config, *, placeholder_only=False):
    grid = encoded.get('image_grid_thw')
    if grid is None:
        return
    merge = config.vision_config.spatial_merge_size
    patch_grid = (1, VGGT_GRID * merge, VGGT_GRID * merge)
    camera_grid = (1, merge, merge)
    image = config.image_token_id
    start, end = config.vision_start_token_id, config.vision_end_token_id
    ids = encoded['input_ids']
    fields = {'input_ids': ids}
    for key in ('labels', 'loss_scale', 'attention_mask', 'mm_token_type_ids'):
        if encoded.get(key) is not None:
            fields[key] = encoded[key]

    expanded = {key: [] for key in fields}
    new_grid = []
    rows = iter(grid.tolist())
    cursor = 0
    patch_count = 1 if placeholder_only else VGGT_GRID**2
    extra = [end, start, *([image] * patch_count), end, start, image]
    for token, run in groupby(ids, key=int):
        length = sum(1 for _ in run)
        stop = cursor + length
        for key, values in fields.items():
            expanded[key].extend(values[cursor:stop])
        if token == image:
            row = next(rows, None)
            if (row is None or row[0] != 1 or row[1] * row[2] != length * merge**2
                    or cursor == 0 or stop == len(ids) or ids[cursor - 1] != start or ids[stop] != end):
                raise ValueError('Expected one complete still-image token block per Qwen image grid')
            new_grid.extend((row, patch_grid, camera_grid))
            expanded['input_ids'].extend(extra)
            for key, value in (('labels', -100), ('loss_scale', 0), ('attention_mask', 1)):
                if key in expanded:
                    expanded[key].extend([value] * len(extra))
            if 'mm_token_type_ids' in expanded:
                image_type = int(fields['mm_token_type_ids'][cursor])
                expanded['mm_token_type_ids'].extend(image_type if t == image else 0 for t in extra)
        cursor = stop
    if next(rows, None) is not None:
        raise ValueError('Missing Qwen image tokens')
    for key, values in fields.items():
        encoded[key] = values.new_tensor(expanded[key]) if hasattr(values, 'new_tensor') else expanded[key]
    encoded['image_grid_thw'] = grid.new_tensor(new_grid)
