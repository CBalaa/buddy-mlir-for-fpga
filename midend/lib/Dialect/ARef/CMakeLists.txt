add_mlir_dialect_library(BuddyARef
  ARef.cpp
  DEPENDS MLIRARefIncGen
  LINK_LIBS PUBLIC
  MLIRIR
  MLIRLinalgDialect
  )
