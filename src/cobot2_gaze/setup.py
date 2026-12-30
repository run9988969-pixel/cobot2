from glob import glob
import os
from setuptools import find_packages, setup

package_name = "cobot2_gaze"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="cobot2",
    maintainer_email="dev@cobot2.local",
    description="Webcam gaze tracking, gaze target confirmation and live table objects.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "gaze_node = cobot2_gaze.gaze_node:main",
            "gaze_app = cobot2_gaze.gaze_app:main",
            "scan_node = cobot2_gaze.scan_node:main",
            "calibration_window = cobot2_gaze.calibration_window:main",
            "table_scene_node = cobot2_gaze.table_scene_node:main",
        ],
    },
)
