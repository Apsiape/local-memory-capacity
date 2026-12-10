The program for the finite checks of Appendix A

capacity_check.py checks finite instances of facts used in the proofs of the paper, the instances that Appendix A lists:

1. the rank bound on random channels whose rows lie in a span of dimension at most four, and the signed-truncation example;
2. the comparison I - K*K >= theta (I - G) on small exact chains, its failure for the common-coin chain, and the singular values of the nonnormal two-site example;
3. cell Poincare constants from exact splice ratios, the skeleton inequality, and the number of slow singular values against q^|S|;
4. the cell and band geometry of the skeleton on two- and three-dimensional tori;
5. the static sweep below the energy barrier for small local codes on the 2 x 8 torus, and the repeated-check example;
6. the shell, union-bound and routing arithmetic of the construction.

Most checks compare two implementations by assertion, and the program stops with an error if a check fails. The two implementations of a check share the model's inputs (the chains, the codes and the layouts), so they guard against coding errors, not against errors in these inputs. The checks concern small instances: they test finite inequalities used in the proofs, not the asymptotic statements, and the program is not a test of the proofs, which are in the text. Arithmetic is exact, in integers and fractions, except where Appendix A marks floating point; random instances come from a fixed seed. The printed report is reproduced verbatim at the end of Appendix A.

From the repository root, run it on any platform with Python 3.8 or later; it uses only the standard library and takes about two minutes:

    python -I -B paper/programs/capacity_check.py

Inside this folder, as Appendix A gives it:

    python -I -B capacity_check.py
