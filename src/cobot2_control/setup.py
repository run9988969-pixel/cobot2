from glob import glob
import os
from setuptools import find_packages, setup

package_name = "cobot2_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="cobot2",
    maintainer_email="dev@cobot2.local",
    description="Canonical ROS 2 task executor and M0609/RG2 manipulation control package.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "task_executor_node = cobot2_control.task_executor_node:main",
            "virtual_scene_pub = cobot2_control.virtual_scene_pub:main",
            "bag_recorder = cobot2_control.bag_recorder:main",
            "real_hw_assistant = cobot2_control.real_hw_assistant:main",
        ],
    },
)
