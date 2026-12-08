#!/bin/sh
# Build the BEZ2018 MEX files with the Command Line Tools clang, using the
# compile and link lines from MATLAB's own clang_maca64.xml recipe.
# Use this when `mex` refuses because full Xcode is not installed/accepted;
# with a working `mex`, matlab/build_bez2018.m does the same thing.
set -eu
MATLABROOT=${MATLABROOT:-/Applications/MATLAB_R2025b.app}
HERE=$(cd "$(dirname "$0")" && pwd)
BEZ=${1:-"$HERE/../upstream/BEZ2018model"}
BUILD="$BEZ/build"
mkdir -p "$BUILD"
CC="xcrun -sdk macosx clang"
ISYSROOT=$(xcrun -sdk macosx --show-sdk-path)
DEFINES="-DMATLAB_DEFAULT_RELEASE=R2017b -DUSE_MEX_CMD -DMATLAB_MEX_FILE"
INCLUDE="-I$MATLABROOT/extern/include -I$MATLABROOT/simulink/include"
CFLAGS="-fno-common -arch arm64 -mmacosx-version-min=12.0 -fexceptions -isysroot $ISYSROOT -fwrapv -ffp-contract=off"
OPTIM="-O2 -DNDEBUG"
LDFLAGS="-Wl,-twolevel_namespace -arch arm64 -mmacosx-version-min=12.0 -Wl,-syslibroot,$ISYSROOT -bundle"
EXPORTS="-Wl,-exported_symbols_list,$MATLABROOT/extern/lib/maca64/c_exportsmexfileversion.map"
LIBS="-L$MATLABROOT/bin/maca64 -weak-lmx -weak-lmex -weak-lmat -lc++"
$CC -c $DEFINES $INCLUDE $CFLAGS $OPTIM "$MATLABROOT/extern/version/c_mexapi_version.c" -o "$BUILD/c_mexapi_version.o"
$CC -c $DEFINES $INCLUDE $CFLAGS $OPTIM "$BEZ/complex.c" -o "$BUILD/complex.o"
for m in model_IHC_BEZ2018 model_Synapse_BEZ2018; do
  $CC -c $DEFINES $INCLUDE $CFLAGS $OPTIM "$BEZ/$m.c" -o "$BUILD/$m.o"
  $CC $LDFLAGS "$BUILD/$m.o" "$BUILD/complex.o" "$BUILD/c_mexapi_version.o" -O $EXPORTS $LIBS -o "$BEZ/$m.mexmaca64"
  echo "built $BEZ/$m.mexmaca64"
done
