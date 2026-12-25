add_mlir_dialect_library(BuddyARef
  ARef.cpp
  DEPENDS
  MLIRARefIncGen
  BuddyARefAttributesIncGen
  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRViewLikeInterface
  )
