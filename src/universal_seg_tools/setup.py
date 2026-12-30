import glob
import os
from setuptools import find_packages, setup

package_name = 'universal_seg_tools'

data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    ('share/' + package_name + '/launch', glob.glob(os.path.join('launch', '*.launch.py'))),
    ('share/' + package_name + '/config', glob.glob(os.path.join('config', '*.yaml'))),
]

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jsb',
    maintainer_email='jsb@local.dev',
    description='Reusable 2-layer ROS 2 instance segmentation package',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'seg_node = universal_seg_tools.seg_node:main',
            'mask_to_3d_node = universal_seg_tools.mask_to_3d_node:main',
        ],
    },
)
