from glob import glob
from setuptools import find_packages, setup

package_name = 'fall_detection_server'
setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Fall detection maintainers',
    maintainer_email='maintainers@example.com',
    description='Distributed GPU fall detection server',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'preprocess_node = fall_detection_server.preprocess_node:main',
        'inference_node = fall_detection_server.inference_node:main',
    ]},
)
