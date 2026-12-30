from setuptools import find_packages, setup

package_name = "cobot2_perception"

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
    description="GT-free RGB-D grasp estimation and 2-step closed-loop refinement for cobot2.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "grasp_estimator_node = cobot2_perception.grasp_estimator_node:main",
            "segment_action_server_node = cobot2_perception.segment_action_server_node:main",
            "legacy_selected_object_bridge = cobot2_perception.legacy_selected_object_bridge:main",
            "run_exp01_self_filter = cobot2_perception.experiment_viz:main_exp01",
            "run_exp02_depth_edge = cobot2_perception.exp02_depth_edge_viz:main_exp02",
            "plot_mcap_episode = cobot2_perception.experiment_viz:main_plot_mcap",
        ],
    },
)
