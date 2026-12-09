from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'adnode_ros2'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools', 'numpy', 'torch'],
    zip_safe=True,
    maintainer='Lasith',
    maintainer_email='lasithdamindu2001new@gmail.com',
    description='AD-NODE adaptive dynamics learning + MPPI controller for RCMR platform.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Main runtime node
            'adnode_node = adnode_ros2.adnode_node:main',
            # Offline trainers
            'train_phase1 = adnode_ros2.train_phase1:main',
            'train_phase2 = adnode_ros2.train_phase2:main',
            # Optional dataset collector that records (x_k, u_k, x_{k+1}, e_k) from /odom + /cmd_vel
            'data_collector = adnode_ros2.data_collector:main',
        ],
    },
)
