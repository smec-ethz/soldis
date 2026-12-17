# Changelog

## [0.2.0](https://github.com/smec-ethz/soldis/compare/0.1.0...0.2.0) (2026-12-17)


### Features

* **active_set:** add ActiveSetSolver wrapping inner nonlinear solvers ([1a122a0](https://github.com/smec-ethz/soldis/commit/1a122a029383d221223544a6cc3caa72f4f7fdcf))
* **newton:** Allow nonsymmetric jacobians in newton solver tangent solve ([#4](https://github.com/smec-ethz/soldis/issues/4)) ([4a5bef1](https://github.com/smec-ethz/soldis/commit/4a5bef16a834899d27598fb346f76e45963e9190))

## [0.1.0](https://github.com/smec-ethz/soldis/compare/0.0.1...0.1.0) (2026-12-10)


### Features

* add a newton solver with line search ([2fc545c](https://github.com/smec-ethz/soldis/commit/2fc545ccfea8fae9c3f76145abda42445d2a1b45))
* add linear solver gmres wrapping the jax one ([6b4276b](https://github.com/smec-ethz/soldis/commit/6b4276be750f71fd3a38d8616f22cd779135c5f6))
* refactor such that the function to solve mustnt have secondary arguments, fully typed ([df59d58](https://github.com/smec-ethz/soldis/commit/df59d58db0c45e16b0998f9a2d0b8d8820bf29e7))


### Bug Fixes

* add preconditioner as attribute to cg solver ([3c36737](https://github.com/smec-ethz/soldis/commit/3c36737cd5a21fd30c5d58798abd41da814fc9f4))
* **cg:** add preconditioner as an argumnet, cg solvers return res_norm and max_iteration reached ([a224ce7](https://github.com/smec-ethz/soldis/commit/a224ce704bb90d80f6065804d9e46ee8a377b691))
* **cg:** add preconditioner as memeber function ([1bf704d](https://github.com/smec-ethz/soldis/commit/1bf704db0bb87b9d457d94389d2ebef77c537c98))
* **cg:** add relative tolerance critera and ability to work in complex space ([e4f247d](https://github.com/smec-ethz/soldis/commit/e4f247d7a70c2c03d8c3446b3fb2689f58895162))
* **cg:** bring back the custom CG for mkaing solver sharding compatible ([0e4b8e9](https://github.com/smec-ethz/soldis/commit/0e4b8e9014ee871e91a0dce9fa26f16d8cb78a0b))
* corrects the newton root solve for multilevel implicit diff ([1399d13](https://github.com/smec-ethz/soldis/commit/1399d133a2507b078535d06807c2ca05c67ea995))
* **linear:** add tatva sparse solver ([e1d32b3](https://github.com/smec-ethz/soldis/commit/e1d32b313a048351d2911dcc9499f4e09f7f82bb))
* **newton:** add jax.debug.print if verbose is set true ([cd1f90f](https://github.com/smec-ethz/soldis/commit/cd1f90f781ee85a3f0c8f7bf89a2a28976f2f9f9))
* remove typevar default argument ([df8139f](https://github.com/smec-ethz/soldis/commit/df8139f4e478a66de8ee888acd2088cdcfe4fbd4))
* **sparse:** allow importing soldis without tatva ([9f8059d](https://github.com/smec-ethz/soldis/commit/9f8059dd66c275c676316c5ccf202ff1419db3da))
* **typing:** require typing-extensions for python 3.12 ([9f8059d](https://github.com/smec-ethz/soldis/commit/9f8059dd66c275c676316c5ccf202ff1419db3da))
* **typing:** TypeVar import from typing_extensions for compatiility for python &lt; 3.13 ([051dfda](https://github.com/smec-ethz/soldis/commit/051dfdab4589e9f1d3344b20f0085a9c8bfb2166))
* use has_aux in lax.custom_root  to return concrete values instead of traced ones ([6ebb2c8](https://github.com/smec-ethz/soldis/commit/6ebb2c8fff2f430d8935e6a92f14c875db59fb8d))


### Documentation

* **examples:** update example to show current state ([ad7c3ec](https://github.com/smec-ethz/soldis/commit/ad7c3ecf3e3bbf00e4d1a463eb880ea36ddec841))


### Miscellaneous Chores

* configure automated releases ([ea8c033](https://github.com/smec-ethz/soldis/commit/ea8c033d02f7e99ac96563cc781a0ff3c2634d4c))
