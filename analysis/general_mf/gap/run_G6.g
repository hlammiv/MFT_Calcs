H := Sp(4,3);; G := Image(SmallerDegreePermutationRepresentation(Image(IsomorphismPermGroup(H))));;
G := Group(SmallGeneratingSet(G));; NAME := "G6";; DIMS := [4, 15];;
Print("Sp(4,3): order ", Size(G), " classes ", NrConjugacyClasses(G), " degree ", LargestMovedPoint(G), "\n");
Read("mat/export4.g"); QUIT;
