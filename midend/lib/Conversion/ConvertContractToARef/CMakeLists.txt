add_mlir_library(ConvertContractToARefPass
  ConvertContractToARef.cpp
  ARefVerify.cpp
  ARefMachine.cpp
  ARefSimulator.cpp
  DEPENDS MLIRARefIncGen
  LINK_LIBS PUBLIC
  BuddyARef
  BuddyARefGemm
  BuddyKernelContract
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRPass
  )
