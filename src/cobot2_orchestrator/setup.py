from glob import glob
import os
from setuptools import find_packages, setup

package_name = "cobot2_orchestrator"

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
    description="Stage A closed-loop task orchestrator, headless voice gateway, and gaze/scene boundary adapters.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "voice_gateway_node = cobot2_orchestrator.voice_gateway_node:main",
            "make_speech = cobot2_orchestrator.make_speech:main",
            "gaze_scene_adapter_node = cobot2_orchestrator.gaze_scene_adapter_node:main",
            "task_orchestrator_node = cobot2_orchestrator.task_orchestrator_node:main",
        ],
    },
)
