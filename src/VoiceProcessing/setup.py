from setuptools import find_packages, setup

package_name = 'voice_processing'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/voice.launch.py']),
        ('share/' + package_name + '/resource', ['resource/hello_rokey_8332_32.tflite']),
    ],
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='yh',
    maintainer_email='ggj99085@gmail.com',
    description='음성에서 도구와 목적지 키워드를 뽑아 ROS2 토픽으로 보내는 패키지',
    license='TODO: License declaration',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'voice_app = voice_processing.main:main',
        ],
    },
)
