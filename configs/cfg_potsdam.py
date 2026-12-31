_base_ = './base_config.py'

# model settings
model = dict(
    classname_path='./configs/prompt_banks/potsdam_vlex_sam3.txt',
    prob_thd=0.1,
    confidence_threshold=0.25,
    bg_idx=5,
    evaluation_class_names=[
        'impervious_surface', 'building', 'low_vegetation', 'tree', 'car',
        'clutter'
    ],
)

# dataset settings
dataset_type = 'PotsdamDataset'
data_root = 'data/Potsdam'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=True,
        data_prefix=dict(
            img_path='img_dir/val',
            seg_map_path='ann_dir/val'),
        pipeline=test_pipeline))
