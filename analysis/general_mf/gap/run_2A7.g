k := First([1..NrPerfectLibraryGroups(5040)], i -> Size(Centre(PerfectGroup(IsPermGroup, 5040, i))) = 2);;
G := PerfectGroup(IsPermGroup, 5040, k);; NAME := "2_A7";; DIMS := [4, 15];;
Print("2.A7 id ", k, " classes ", NrConjugacyClasses(G), "\n");
Read("mat/export4.g"); QUIT;
