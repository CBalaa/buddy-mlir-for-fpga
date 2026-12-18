add_mlir_library(LowerARefToBDLPass
  BDLPlan.cpp
  LowerARefToBDL.cpp
  DEPENDS MLIRARefIncGen MLIRBDLIncGen
  LINK_LIBS PUBLIC
  BuddyARefGemm
  BuddyBDL
  ConvertContractToARefPass
  MLIRFuncDialect
  MLIRPass
  MLIRSCFDialect
  )
