add_mlir_dialect_library(BuddyBDL
  BDL.cpp
  BDLVerify.cpp
  DEPENDS MLIRBDLIncGen
  LINK_LIBS PUBLIC
  MLIRIR
  )
