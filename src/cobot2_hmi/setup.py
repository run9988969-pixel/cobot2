from setuptools import find_packages, setup

package_name = "cobot2_hmi"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="cobot2",
    maintainer_email="dev@cobot2.local",
    description="Canonical ROS 2 HMI console for cobot2.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "cobot2_hmi = cobot2_hmi.app:main",
            "voice_window = cobot2_hmi.voice_window:main",
        ],
    },
)
