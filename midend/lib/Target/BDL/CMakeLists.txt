add_mlir_translation_library(BuddyBDLToCTranslation
  BDLToC.cpp

  DEPENDS
  MLIRBDLIncGen

  LINK_LIBS PUBLIC
  BuddyBDL
  MLIRIR
  MLIRTranslateLib
  )
