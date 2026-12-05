S := Sp(4,3);; P := Image(SmallerDegreePermutationRepresentation(Image(IsomorphismPermGroup(S))));;
M := Filtered(List(ConjugacyClassesMaximalSubgroups(P), Representative), H -> Size(H) = 1440);;
Print("maximal subgroups of order 1440: ", Length(M), "\n");
chi := First(Irr(CharacterTable(P)), x -> x[1] = 4);;
rho := IrreducibleRepresentationsDixon(P, chi);;
for K in M do
  mats := List(GeneratorsOfGroup(K), g -> g^rho);
  G := Group(Concatenation(mats, [E(4) * IdentityMat(4)]));
  Print("order ", Size(G), " classes ", NrConjugacyClasses(G), "\n");
  if Size(G) = 2880 and NrConjugacyClasses(G) = 34 then
    G := Image(IsomorphismPermGroup(G));; NAME := "SL2_9_d_C2_d_C2";; DIMS := [4,5,10];;
    Read("mat/export4.g.noquit"); Read("mat/subgroups.g.noquit"); fi;
od;
QUIT;
