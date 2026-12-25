add_mlir_library(LowerARefToBDLPass
  BDLPlan.cpp
  LowerARefToBDL.cpp
  DEPENDS MLIRARefIncGen BuddyARefAttributesIncGen MLIRBDLIncGen
  LINK_LIBS PUBLIC
  BuddyARefGemm
  BuddyBDL
  ConvertContractToARefPass
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  )
