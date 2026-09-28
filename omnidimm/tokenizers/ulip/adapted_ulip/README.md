# ULIP-2

This is a (fairly) minimal subset of the ULIP repo to allow for inference to be ran with point clouds.

I've cut out models other than pointbert, which should be added in if they are to be used. These include:

- `customized_backbone`
- `pointmlp`
- `pointnet2`
- `pointnext`

If these are to be added back, import pathing should be changed to be relative to the top level `slmm` module. For pointnext, installation will also have to be modified. Model definitions will also have to be added back to `ULIP_models.py`.

Checkpoints have to be downloaded from huggingface first due to their size. For now this can be done with ... but will be adapted later to happen automatically upon running if needed.

The current checkpoint being used is `ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt`. It was trained with 10k points (or a mix of 10k, 8k and 2k?) but seems to work fine with the 8192 point clouds we've generated.
