import json
import os
import config


class ItemDetection:

    def __init__(self):

        self.items = {
            "left_camera": {},
            "right_camera": {}
        }

        if os.path.exists(config.ITEMS_FILE):
            with open(config.ITEMS_FILE, "r") as f:
                self.items = json.load(f)

    def detect(self, x, y, z, side):

        if x is None:
            return None

        for name, data in self.items[side].items():

            if ((x - data["x"])**2 +
                (y - data["y"])**2)**0.5 < data["radius_xy"] \
               and abs(z - data["z"]) < data["radius_z"]:

                return name

        return None
    
    def save(self):
        with open(config.ITEMS_FILE, "w") as f:
            json.dump(self.items, f, indent=4)
