import setuptools

setuptools.setup(
    name='streamgp',
    version='0.1.0',
    description='Online regression on a stream of data points, with Gaussian process kernels shared by all points.',
    long_description=open("README.md").read(),
    long_description_content_type='text/markdown',
    url='http://github.com/anderkve/pygptreeo',
    packages=['streamgp'],
    install_requires=['numpy', 'scipy'],
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: GNU General Public License v3 (GPLv3)',
        'Programming Language :: Python :: 3',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ]
)
