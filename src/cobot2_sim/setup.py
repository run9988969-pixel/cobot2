from glob import glob
import os
from setuptools import find_packages, setup

package_name = "cobot2_sim"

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
            "verify_gazebo_e2e = cobot2_sim.verify_gazebo_e2e:main",
            "build_scan_world = cobot2_sim.build_scan_world:main",
        ],
    },
)
