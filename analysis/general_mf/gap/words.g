# Needs G, NAME. For every conjugacy class of subgroups H: |H| and generators of a representative
# as words in GeneratorsOfGroup(G) (the generators whose irrep images are in <NAME>.g4).
hom := EpimorphismFromFreeGroup(G);;
out := OutputTextFile(Concatenation("w/", NAME, ".words"), false);; SetPrintFormattingStatus(out, false);;
PrintTo(out, "ngens ", Length(GeneratorsOfGroup(G)), "\n");;
for C in ConjugacyClassesSubgroups(G) do
  H := Representative(C);
  AppendTo(out, "H ", Size(H), " ", List(SmallGeneratingSet(H), h -> LetterRepAssocWord(PreImagesRepresentative(hom, h))), "\n");
od;
CloseStream(out);;
