import os
import numpy as np
import zarr

# using default values, air_density of 1.205, stream_velocity of 30

def add_globals(root):
    for name in os.listdir(root):
        if not name.endswith(".zarr"):
            continue
        path = os.path.join(root, name)
        g = zarr.open_group(path, mode="a")
        if "air_density" not in g:
            g.create_array("air_density", data=np.array([1.205], dtype=np.float32))
        if "stream_velocity" not in g:
            g.create_array("stream_velocity", data=np.array([30.0], dtype=np.float32))

add_globals("./drivaer_data.processed.surface/train")
add_globals("./drivaer_data.processed.surface/val")
print("Done")
