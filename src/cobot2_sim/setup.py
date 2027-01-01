from glob import glob
import os
from setuptools import find_packages, setup

package_name = "cobot2_sim"


def _collect_model_files():
    entries = []
    models_root = "models"
    if not os.path.isdir(models_root):
        return entries
    for entry in sorted(os.listdir(models_root)):
        mdir = os.path.join(models_root, entry)
        if os.path.isdir(mdir):
            files = sorted(glob(os.path.join(mdir, "*")))
            if files:
                entries.append((os.path.join("share", package_name, "models", entry), files))
    return entries


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.sdf")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*.xacro")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        *_collect_model_files(),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="cobot2",
    maintainer_email="dev@cobot2.local",
    description="Gazebo Harmonic physics simulation stack for cobot2.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "gz_rg2_bridge_node = cobot2_sim.gz_rg2_bridge_node:main",
            "gz_ft_and_button_bridge = cobot2_sim.gz_ft_and_button_bridge:main",
            "gz_seg_gt_node = cobot2_sim.gz_seg_gt_node:main",
            "prepare_gz_urdf = cobot2_sim.prepare_gz_urdf:main",
            "verify_gazebo_e2e = cobot2_sim.verify_gazebo_e2e:main",
            "build_scan_world = cobot2_sim.build_scan_world:main",
        ],
    },
)
