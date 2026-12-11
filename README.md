## libNeuralFoil

libNeuralFoil is a C++ library implementation of Peter Sharpe's [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil).
NeuralFoil is a neural network model of airfoil performance trained on a large set of
[XFoil](https://web.mit.edu/drela/Public/web/xfoil/) runs.

This library version of NeuralFoil is intended for tight integration into C++ programs without introducing a Python
dependency on the resulting binary.

libNeuralFoil uses the NeuralFoil model as stored in compressed NumPy data files distributed with the NeuralFoil project.
[libnpy](https://github.com/matajoh/libnpy) is used to read these files.  libpny uses a bundled version of
[miniz](https://github.com/richgel999/miniz) to decompress the `*.npz` files.

libNeuralFoil is currently based on NeuralFoil version 0.3.2.  It may be updated in the future as NeuralFoil continues
to be developed.

## Compiling libNeuralFoil

libNeuralFoil uses CMake as a build system.  An example project using CMake is included in the `example` folder.
libNeuralFoil can be added to a CMake project via `FetchContent`.

```
include( FetchContent )

FetchContent_Declare( libneuralfoil
        GIT_REPOSITORY https://github.com/ramcdona/libNeuralFoil
        GIT_TAG origin/main
)

FetchContent_MakeAvailable( libneuralfoil )

target_link_libraries( mytarget PUBLIC
        neuralfoil
)
```

The libNeuralFoil CMake project automatically takes care of building a bundled copy of libnpy and its bundled miniz.
If you do not want to use CMake for some reason, libNeuralFoil is just two files (one source and one header) that can
easily be included in your project.  However, the libpny / miniz dependency is slightly more complex and will still
need to be built and linked into your project.

The `neuralfoil` CMake target includes a property `RESOURCE_DIR` that identifies a directory that contains
the NeuralFoil data files.  You can add a CMake command to copy the data files to your build directory, or into
your program's installation package.

```
get_target_property( neuralfoil_RESOURCE_DIR neuralfoil RESOURCE_DIR )
```

##### All project variables:

   - `LNF_BUILD_TESTS` -- Set this variable to enable building some low-level tests.
   - `LNF_BUILD_DOCUMENTATION` -- Set this variable to use Doxygen to build API documentation.

## Usage

libNeuralFoil provides a single class `nf::neuralfoil` in the `nf` namespace.  `nf::neuralfoil` provides a simple
public API with methods to `load` a NeuralFoil model from a file and to `evaluate` that model.

Loading a model from file is substantially more expensive than a single evaluation of the model.  Consequently,
if your program is going to evaluate the NeuralFoil model repeatedly (the expected use case), you should take care
to load the model once and keep the `nf::neuralfoil` class instance in scope for the duration of your program.

The example use of libNeuralFoil from the `example` folder is included below.  In this situation, the majority of
code is setting up the sample inputs for the model and variables to hold the model outputs.  Instancing the class,
loading the model, and evaluating the model each take a single line of code.

```
#include "neuralfoil.h"
#include <vector>

int main()
{
    // CST coefficients for NACA 4412 airfoil.
    std::vector < double > CST_up = {
        0.18109497123192536, 0.2126841855378795, 0.28098503347171055,
        0.24864887442714956, 0.2402814006497832, 0.2726284343621469,
        0.2577647399772107, 0.27817638080391327
    };

    std::vector < double > CST_low = {
        -0.16965145937914555, -0.09364138259246524, -0.06345895875250755,
        -0.006796600807436377, -0.09024470493931744, 0.020818449122134496,
        -0.03575216051938629, -0.0022362344439678192
    };

    double CST_le = 0.10647339061374347;
    double CST_te = 0.0025720113171501307;

    double alpha = 5.159747295611583;
    double Re = 1000302.1671445925;

    double n_crit = 9.0;
    double xtr_upper = 1.0;
    double xtr_lower = 1.0;

    // Outputs
    double analysis_confidence;
    double CL;
    double CD;
    double CM;
    double Top_Xtr;
    double Bot_Xtr;
    std::vector < double > upper_bl_ue_over_vinf;
    std::vector < double > lower_bl_ue_over_vinf;
    std::vector < double > upper_theta;
    std::vector < double > lower_theta;
    std::vector < double > upper_H;
    std::vector < double > lower_H;

    nf::neuralfoil nf;
    nf.load( "nn-xlarge.npz", "scaled_input_distribution.npz" );

    nf.evaluate( analysis_confidence,
                 CL,
                 CD,
                 CM,
                 Top_Xtr,
                 Bot_Xtr,
                 upper_bl_ue_over_vinf,
                 lower_bl_ue_over_vinf,
                 upper_theta,
                 lower_theta,
                 upper_H,
                 lower_H,
                 CST_up,
                 CST_low,
                 CST_le,
                 CST_te,
                 alpha * M_PI / 180.0,
                 Re,
                 n_crit,
                 xtr_upper,
                 xtr_lower );

    return 0;
}
```

## Derivatives

libNeuralFoil evaluates exact derivatives of the model outputs with respect to its inputs.  Three kinds of method
return them, and they differ in which derivatives they return and in what that costs.

   - `evaluate_with_derivatives` returns a full Jacobian: the 6 scalar outputs (or all 198 outputs, with the boundary
     layer distributions) with respect to all 23 inputs.
   - `evaluate_with_derivatives_wrt` returns the derivatives of the 6 scalar outputs with respect to the inputs you
     list.  Its cost grows with the number of inputs listed.
   - `evaluate_with_derivatives_of` returns the derivatives of the scalar outputs you list with respect to all 23
     inputs.  Its cost grows with the number of outputs listed.

Inputs and outputs are named by `nf::neuralfoil::INPUT_INDEX` (`IN_CST_UP` to `IN_XTR_LOWER`, in the order of the
`evaluate` arguments) and `nf::neuralfoil::OUTPUT_INDEX` (`OUT_CONFIDENCE`, `OUT_CL`, `OUT_CD`, `OUT_CM`,
`OUT_TOP_XTR`, `OUT_BOT_XTR`).  Each method also returns the values of the scalar outputs, so no separate `evaluate`
call is needed.

### Choosing a method

Use `evaluate_with_derivatives_wrt` when you want derivatives with respect to fewer inputs than the outputs you need,
and `evaluate_with_derivatives_of` when you want derivatives of fewer outputs than the inputs you need.  Use
`evaluate_with_derivatives` only when you want every derivative.

The table gives the time of each call relative to `evaluate` of the 6 scalar outputs, with the xlarge model.  The
forward-mode ratios are about the same for every model.  The reverse-mode ratios grow with the model: the 6 scalar
outputs by 23 inputs cost 2.8 at xxsmall and 5.4 at xxxlarge.

| Call                                                    | Returns                         | Cost |
|---------------------------------------------------------|---------------------------------|-----:|
| `evaluate`, 6 scalar outputs                            | values                          |  1.0 |
| `evaluate`, all 198 outputs                             | values                          |  1.3 |
| `evaluate_with_derivatives_wrt`, `{ IN_ALPHA }`         | 6 outputs by 1 input            |  1.4 |
| `evaluate_with_derivatives_wrt`, `{ IN_ALPHA, IN_RE }`  | 6 outputs by 2 inputs           |  1.8 |
| `evaluate_with_derivatives_of`, `{ OUT_CD }`            | 1 output by 23 inputs           |  2.1 |
| `evaluate_with_derivatives_of`, 4 outputs               | 4 outputs by 23 inputs          |  3.6 |
| `evaluate_with_derivatives`, 6 scalar outputs           | 6 outputs by 23 inputs          |  4.7 |
| `evaluate_with_derivatives_wrt`, all 23 inputs          | 6 outputs by 23 inputs          | 10.9 |
| `evaluate_with_derivatives`, all 198 outputs            | 198 outputs by 23 inputs        |   17 |

With the xlarge model on an Apple M1, `evaluate` of the 6 scalar outputs takes 16 us.

### Finding alpha for a target CL

To find the angle of attack that gives a target lift coefficient, iterate Newton's method on alpha with
`evaluate_with_derivatives_wrt` and `{ IN_ALPHA }`.  Each call returns CL and dCL/dalpha together.

```
const double CL_target = 0.5;
double alpharad = 0.0;
std::vector < std::vector < double > > jacobian;

for ( int iter = 0; iter < 20; iter++ )
{
    nf.evaluate_with_derivatives_wrt( analysis_confidence, CL, CD, CM, Top_Xtr, Bot_Xtr, jacobian,
                                      { nf::neuralfoil::IN_ALPHA },
                                      CST_up, CST_low, CST_le, CST_te, alpharad, Re );

    const double dalpha = ( CL_target - CL ) / jacobian[ nf::neuralfoil::OUT_CL ][ 0 ];
    alpharad += dalpha;

    if ( std::abs( dalpha ) < 1e-10 )
    {
        break;
    }
}
```

When Re changes with the solution too, list `{ IN_ALPHA, IN_RE }` and read dCL/dRe from column 1.  The same call
gives the derivatives of CD and CM, in rows `OUT_CD` and `OUT_CM`.

The analytic derivative is cheaper than finite differences of `evaluate` and has no step size to choose.  With the
xlarge model, a central difference costs two value evaluations (2.0) against 1.4 for `evaluate_with_derivatives_wrt`.
A one-sided difference, when CL at the current alpha is already known, costs one more evaluation (1.0), but its
error is first order in the step: over -6 to 14 degrees it is 6.6e-5 per radian with a step of 1e-6 radians, against
1.8e-8 for the central difference.

### Drag gradient

Once alpha is known, `evaluate_with_derivatives_of` with `{ OUT_CD }` gives CD and its derivative with respect to all
23 inputs in one call, for example the CST weights in a shape optimization.

```
nf.evaluate_with_derivatives_of( analysis_confidence, CL, CD, CM, Top_Xtr, Bot_Xtr, jacobian,
                                 { nf::neuralfoil::OUT_CD },
                                 CST_up, CST_low, CST_le, CST_te, alpharad, Re );

const double dCD_dalpha = jacobian[ 0 ][ nf::neuralfoil::IN_ALPHA ];
const double dCD_dRe = jacobian[ 0 ][ nf::neuralfoil::IN_RE ];
```

This costs 2.1 value evaluations.  The full scalar Jacobian from `evaluate_with_derivatives` costs 4.7, and
`evaluate_with_derivatives_wrt` with all 23 inputs costs 10.9.

### Threads

All evaluations are `const` and keep no state between calls, so one loaded `nf::neuralfoil` may be evaluated from many
threads at once.  Each call runs on the calling thread only; libNeuralFoil starts no threads of its own.  Do not call
`load` while another thread evaluates the same object.

### SIMD

The matrix products use SIMD instructions chosen when libNeuralFoil is compiled: NEON on 64-bit ARM, AVX2 with FMA
when the compiler builds for it, SSE2 on other x86-64, and plain C++ otherwise.  Define `LNF_NO_SIMD` to use plain
C++ everywhere.  Results from different instruction sets differ only in the last bits.

## Contact

Questions about libNeuralFoil are best directed to the [OpenVSP Google Group](https://groups.google.com/g/openvsp).

## License

Like NeuralFoil, libNeuralFoil is licensed under [the MIT license](LICENSE.txt).
