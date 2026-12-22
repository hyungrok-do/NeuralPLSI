# Population calculation: generated tables

Means over seeds 0-2 (Monte Carlo SE in parentheses). Jackknife-corrected unless noted.

## Trace fraction removed, gamma target, K = 60, jackknife

| exposures | design | outcome | link | output | input | both | both_spline4 | both_spline6 | both_spline10 | both_dspline6 | both_full6 | both_full10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | independent | continuous | sigmoid | — | — | — | — | — | — | — | — | — |
| normal | independent | binary | sigmoid | 0.99937 | 0.77805 | 1.00006 | 1.00008 | 1.00008 | 1.00008 | 1.00011 | 1.00008 | 1.00007 |
| normal | independent | continuous | threshold | — | — | — | — | — | — | — | — | — |
| normal | independent | binary | threshold | 0.99965 | 0.70880 | 1.00005 | 0.99997 | 0.99998 | 0.99995 | 1.00004 | 0.99995 | 0.99985 |
| t | independent | continuous | sigmoid | — | — | — | — | — | — | — | — | — |
| normal | independent | cox | threshold | 0.99971 | 0.47511 | 1.00001 | 0.99997 | 0.99994 | 0.99998 | 0.99997 | 0.99986 | 0.99990 |
| normal | independent | cox | sigmoid | 0.99968 | 0.64139 | 1.00005 | 1.00007 | 1.00006 | 1.00007 | 1.00013 | 1.00009 | 1.00010 |
| t | independent | continuous | threshold | — | — | — | — | — | — | — | — | — |
| t | independent | binary | sigmoid | 0.99950 | 0.70057 | 1.00023 | 1.00024 | 1.00023 | 1.00026 | 1.00027 | 1.00026 | 1.00023 |
| t | independent | binary | threshold | 1.00008 | 0.67531 | 1.00051 | 1.00047 | 1.00045 | 1.00043 | 1.00044 | 1.00044 | 1.00040 |
| uniform | independent | continuous | sigmoid | — | — | — | — | — | — | — | — | — |
| uniform | independent | continuous | threshold | — | — | — | — | — | — | — | — | — |
| t | independent | cox | sigmoid | 0.99969 | 0.52182 | 1.00001 | 1.00003 | 1.00014 | 1.00021 | 1.00017 | 1.00025 | 1.00020 |
| t | independent | cox | threshold | 0.99997 | 0.44369 | 1.00025 | 1.00026 | 1.00030 | 1.00044 | 1.00026 | 1.00030 | 1.00031 |
| uniform | independent | binary | sigmoid | 0.99935 | 0.62860 | 0.99993 | 0.99994 | 0.99994 | 0.99994 | 0.99994 | 0.99993 | 0.99993 |
| uniform | independent | binary | threshold | 0.99961 | 0.62230 | 0.99994 | 0.99988 | 0.99992 | 0.99993 | 0.99990 | 0.99994 | 0.99995 |
| skewed | independent | continuous | sigmoid | — | — | — | — | — | — | — | — | — |
| uniform | independent | cox | sigmoid | 0.99943 | 0.41843 | 0.99957 | 0.99981 | 0.99992 | 0.99997 | 0.99997 | 0.99997 | 1.00000 |
| uniform | independent | cox | threshold | 0.99992 | 0.41372 | 1.00002 | 1.00005 | 1.00008 | 1.00013 | 1.00009 | 1.00014 | 1.00017 |
| skewed | independent | continuous | threshold | — | — | — | — | — | — | — | — | — |
| skewed | independent | binary | sigmoid | 0.99929 | 0.80438 | 0.99994 | 0.99990 | 0.99990 | 0.99993 | 0.99995 | 0.99992 | 0.99992 |
| skewed | independent | binary | threshold | 0.99962 | 0.68738 | 1.00012 | 1.00005 | 0.99991 | 1.00001 | 0.99997 | 0.99990 | 1.00002 |
| normal | linear_dep | continuous | sigmoid | 0.91720 | 0.46237 | 0.98324 | 0.99998 | 0.99996 | 0.99996 | 0.99947 | 0.99997 | 0.99997 |
| normal | linear_dep | continuous | threshold | 0.49717 | 0.30042 | 0.50033 | 0.99997 | 0.99997 | 0.99996 | 0.97544 | 0.99997 | 0.99995 |
| skewed | independent | cox | sigmoid | 0.99947 | 0.65776 | 0.99991 | 0.99991 | 0.99994 | 0.99995 | 0.99992 | 0.99997 | 0.99991 |
| skewed | independent | cox | threshold | 0.99946 | 0.49065 | 0.99993 | 0.99989 | 0.99990 | 0.99991 | 0.99991 | 0.99986 | 0.99993 |
| normal | linear_dep | binary | sigmoid | 0.95096 | 0.61395 | 0.99063 | 1.00002 | 1.00002 | 1.00002 | 0.99974 | 1.00002 | 1.00001 |
| normal | linear_dep | binary | threshold | 0.52273 | 0.36324 | 0.52282 | 1.00000 | 1.00000 | 0.99999 | 0.97688 | 0.99999 | 0.99997 |
| normal | even_dep | continuous | sigmoid | -0.00001 | -0.00000 | -0.00001 | 0.99998 | 0.99996 | 0.99996 | 0.69053 | 0.99997 | 0.99997 |
| normal | even_dep | continuous | threshold | 0.02776 | 0.04019 | 0.38036 | 0.99997 | 0.99997 | 0.99996 | 0.88895 | 0.99997 | 0.99995 |
| normal | linear_dep | cox | sigmoid | 0.93465 | 0.46366 | 0.98678 | 1.00001 | 1.00000 | 1.00001 | 0.99971 | 1.00001 | 1.00002 |
| normal | even_dep | binary | sigmoid | 0.40434 | 0.31480 | 0.40462 | 1.00002 | 1.00002 | 1.00002 | 0.84005 | 1.00001 | 1.00001 |
| normal | even_dep | binary | threshold | 0.20887 | 0.20174 | 0.46474 | 1.00000 | 1.00000 | 0.99999 | 0.89589 | 0.99999 | 0.99997 |
| normal | linear_dep | cox | threshold | 0.84305 | 0.36164 | 0.84451 | 0.99998 | 0.99998 | 0.99998 | 0.99166 | 0.99996 | 0.99997 |
| normal | kink_dep | continuous | sigmoid | -0.00001 | -0.00000 | -0.00001 | 0.87697 | 0.96299 | 0.99838 | 0.86652 | 0.99727 | 0.99978 |
| normal | kink_dep | continuous | threshold | 0.05115 | 0.03332 | 0.47161 | 0.99024 | 0.99968 | 0.99996 | 0.82195 | 0.99995 | 0.99995 |
| normal | even_dep | cox | sigmoid | 0.41184 | 0.25063 | 0.49617 | 1.00001 | 1.00000 | 1.00001 | 0.99238 | 1.00001 | 1.00002 |
| normal | kink_dep | binary | sigmoid | 0.36835 | 0.28678 | 0.36861 | 0.91911 | 0.97354 | 0.99858 | 0.93405 | 0.99799 | 0.99983 |
| normal | kink_dep | binary | threshold | 0.20652 | 0.19496 | 0.52133 | 0.99397 | 0.99980 | 0.99999 | 0.83415 | 0.99998 | 0.99997 |
| normal | even_dep | cox | threshold | 0.26634 | 0.16500 | 0.55144 | 0.99998 | 0.99998 | 0.99998 | 0.98815 | 0.99996 | 0.99997 |
| normal | step_dep | continuous | sigmoid | 0.36754 | 0.09759 | 0.51764 | 0.75571 | 0.84472 | 0.91049 | 0.88911 | 0.92517 | 0.96589 |
| normal | kink_dep | cox | sigmoid | 0.41986 | 0.24633 | 0.48758 | 0.93114 | 0.97765 | 0.99887 | 0.99701 | 0.99827 | 0.99988 |
| normal | step_dep | continuous | threshold | 0.30168 | 0.00968 | 0.68830 | 0.83709 | 0.84783 | 0.91339 | 0.87798 | 0.93396 | 0.95385 |
| normal | step_dep | binary | sigmoid | 0.58435 | 0.36007 | 0.68907 | 0.85250 | 0.90264 | 0.94132 | 0.93252 | 0.95392 | 0.97736 |
| normal | step_dep | binary | threshold | 0.41100 | 0.17887 | 0.69974 | 0.87217 | 0.88426 | 0.93528 | 0.89767 | 0.95012 | 0.96560 |
| normal | kink_dep | cox | threshold | 0.30738 | 0.15940 | 0.64004 | 0.99070 | 0.99969 | 0.99998 | 0.97632 | 0.99995 | 0.99997 |
| normal | step_dep | cox | sigmoid | 0.53806 | 0.22298 | 0.73749 | 0.84753 | 0.88659 | 0.92908 | 0.91203 | 0.94103 | 0.97319 |
| normal | step_dep | cox | threshold | 0.54443 | 0.09693 | 0.84478 | 0.85949 | 0.86737 | 0.92367 | 0.91694 | 0.94155 | 0.95896 |

## Trace fraction removed, tangent target, K = 60, jackknife

| exposures | design | outcome | link | output | input | both | both_spline4 | both_spline6 | both_spline10 | both_dspline6 | both_full6 | both_full10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | independent | continuous | sigmoid | 0.74036 | 0.99989 | 0.99989 | 0.99992 | 0.99993 | 0.99997 | 0.99996 | 0.99999 | 1.00000 |
| normal | independent | binary | sigmoid | 0.71693 | 0.99993 | 0.99994 | 1.00001 | 1.00003 | 1.00013 | 1.00008 | 1.00017 | 1.00021 |
| normal | independent | continuous | threshold | 0.68901 | 0.99950 | 0.99956 | 0.99970 | 0.99975 | 0.99993 | 0.99998 | 1.00020 | 1.00027 |
| normal | independent | binary | threshold | 0.67361 | 0.99930 | 0.99936 | 0.99954 | 0.99961 | 0.99991 | 0.99990 | 1.00022 | 1.00046 |
| t | independent | continuous | sigmoid | 0.65191 | 0.99972 | 0.99988 | 0.99993 | 0.99994 | 0.99998 | 1.00001 | 1.00001 | 0.99994 |
| normal | independent | cox | threshold | 0.42549 | 0.99963 | 0.99979 | 1.00009 | 1.00021 | 1.00123 | 1.00076 | 1.00217 | 1.00204 |
| normal | independent | cox | sigmoid | 0.55576 | 1.00095 | 1.00096 | 1.00101 | 1.00108 | 1.00132 | 1.00127 | 1.00133 | 1.00139 |
| t | independent | continuous | threshold | 0.65962 | 0.99753 | 0.99789 | 0.99960 | 0.99976 | 0.99987 | 0.99998 | 0.99999 | 1.00026 |
| t | independent | binary | sigmoid | 0.62242 | 0.99971 | 0.99985 | 0.99994 | 0.99995 | 1.00009 | 1.00009 | 1.00009 | 1.00008 |
| t | independent | binary | threshold | 0.63742 | 0.99723 | 0.99751 | 0.99938 | 0.99955 | 0.99994 | 1.00002 | 1.00050 | 1.00080 |
| uniform | independent | continuous | sigmoid | 0.58637 | 0.99808 | 0.99919 | 0.99975 | 0.99978 | 0.99985 | 0.99983 | 0.99983 | 0.99997 |
| uniform | independent | continuous | threshold | 0.60682 | 0.98971 | 0.99155 | 0.99843 | 0.99900 | 0.99945 | 0.99937 | 1.00031 | 1.00063 |
| t | independent | cox | sigmoid | 0.42921 | 1.00028 | 1.00041 | 1.00045 | 1.00045 | 1.00055 | 1.00062 | 1.00061 | 1.00026 |
| t | independent | cox | threshold | 0.39527 | 0.99791 | 0.99865 | 1.00117 | 1.00130 | 1.00135 | 1.00150 | 1.00088 | 1.00132 |
| uniform | independent | binary | sigmoid | 0.52801 | 0.99739 | 0.99840 | 0.99914 | 0.99919 | 0.99929 | 0.99925 | 0.99935 | 0.99975 |
| uniform | independent | binary | threshold | 0.56371 | 0.98728 | 0.98859 | 0.99706 | 0.99781 | 0.99850 | 0.99875 | 1.00023 | 1.00074 |
| skewed | independent | continuous | sigmoid | 0.71283 | 0.96526 | 0.96706 | 0.99521 | 0.99846 | 0.99994 | 0.99982 | 0.99993 | 0.99999 |
| uniform | independent | cox | sigmoid | 0.32779 | 0.99691 | 0.99800 | 0.99874 | 0.99880 | 0.99886 | 0.99879 | 0.99868 | 0.99944 |
| uniform | independent | cox | threshold | 0.35121 | 0.98765 | 0.99157 | 0.99984 | 1.00073 | 1.00140 | 1.00129 | 1.00170 | 1.00281 |
| skewed | independent | continuous | threshold | 0.62507 | 0.95685 | 0.96685 | 0.97920 | 0.98476 | 0.99095 | 1.00043 | 1.00103 | 1.00096 |
| skewed | independent | binary | sigmoid | 0.68913 | 0.95129 | 0.95309 | 0.99476 | 0.99821 | 0.99977 | 0.99968 | 0.99977 | 0.99980 |
| skewed | independent | binary | threshold | 0.60941 | 0.94772 | 0.95778 | 0.97352 | 0.97988 | 0.98750 | 0.99995 | 1.00097 | 1.00082 |
| normal | linear_dep | continuous | sigmoid | 0.69918 | 0.99987 | 0.99987 | 0.99990 | 0.99992 | 0.99996 | 0.99995 | 0.99999 | 1.00000 |
| normal | linear_dep | continuous | threshold | 0.65146 | 0.99945 | 0.99951 | 0.99966 | 0.99972 | 0.99992 | 0.99997 | 1.00023 | 1.00031 |
| skewed | independent | cox | sigmoid | 0.54309 | 0.97051 | 0.97186 | 0.99444 | 0.99852 | 1.00042 | 1.00039 | 1.00049 | 1.00071 |
| skewed | independent | cox | threshold | 0.40176 | 0.94524 | 0.96311 | 0.97318 | 0.98111 | 0.98965 | 1.00152 | 1.00285 | 1.00305 |
| normal | linear_dep | binary | sigmoid | 0.69563 | 0.99992 | 0.99993 | 1.00001 | 1.00003 | 1.00014 | 1.00008 | 1.00019 | 1.00024 |
| normal | linear_dep | binary | threshold | 0.64533 | 0.99924 | 0.99931 | 0.99950 | 0.99958 | 0.99990 | 0.99988 | 1.00024 | 1.00050 |
| normal | even_dep | continuous | sigmoid | 0.74035 | 0.99988 | 0.99988 | 0.99992 | 0.99993 | 0.99997 | 0.99996 | 0.99999 | 1.00000 |
| normal | even_dep | continuous | threshold | 0.72653 | 0.99950 | 0.99956 | 0.99970 | 0.99975 | 0.99993 | 0.99997 | 1.00021 | 1.00028 |
| normal | linear_dep | cox | sigmoid | 0.55588 | 1.00101 | 1.00099 | 1.00105 | 1.00112 | 1.00137 | 1.00132 | 1.00138 | 1.00144 |
| normal | even_dep | binary | sigmoid | 0.71691 | 0.99991 | 0.99992 | 1.00001 | 1.00003 | 1.00013 | 1.00007 | 1.00017 | 1.00021 |
| normal | even_dep | binary | threshold | 0.70221 | 0.99929 | 0.99936 | 0.99953 | 0.99960 | 0.99990 | 0.99989 | 1.00023 | 1.00047 |
| normal | linear_dep | cox | threshold | 0.37180 | 0.99964 | 0.99977 | 1.00010 | 1.00023 | 1.00135 | 1.00082 | 1.00237 | 1.00223 |
| normal | kink_dep | continuous | sigmoid | 0.74036 | 0.99988 | 0.99988 | 0.99991 | 0.99993 | 0.99997 | 0.99996 | 0.99999 | 1.00000 |
| normal | kink_dep | continuous | threshold | 0.73536 | 0.99951 | 0.99956 | 0.99970 | 0.99975 | 0.99993 | 0.99998 | 1.00020 | 1.00028 |
| normal | even_dep | cox | sigmoid | 0.57562 | 1.00101 | 1.00101 | 1.00101 | 1.00109 | 1.00133 | 1.00129 | 1.00134 | 1.00140 |
| normal | kink_dep | binary | sigmoid | 0.71692 | 0.99992 | 0.99992 | 1.00000 | 1.00002 | 1.00013 | 1.00007 | 1.00017 | 1.00021 |
| normal | kink_dep | binary | threshold | 0.71135 | 0.99931 | 0.99937 | 0.99953 | 0.99960 | 0.99990 | 0.99989 | 1.00023 | 1.00047 |
| normal | even_dep | cox | threshold | 0.48529 | 0.99973 | 0.99985 | 1.00010 | 1.00022 | 1.00128 | 1.00078 | 1.00225 | 1.00211 |
| normal | step_dep | continuous | sigmoid | 0.74863 | 0.99988 | 0.99988 | 0.99992 | 0.99994 | 0.99997 | 0.99997 | 1.00000 | 1.00000 |
| normal | kink_dep | cox | sigmoid | 0.57283 | 1.00103 | 1.00102 | 1.00102 | 1.00108 | 1.00133 | 1.00128 | 1.00134 | 1.00139 |
| normal | step_dep | continuous | threshold | 0.73857 | 0.99952 | 0.99957 | 0.99972 | 0.99977 | 0.99993 | 0.99998 | 1.00021 | 1.00028 |
| normal | step_dep | binary | sigmoid | 0.73252 | 0.99992 | 0.99992 | 1.00000 | 1.00003 | 1.00013 | 1.00008 | 1.00017 | 1.00021 |
| normal | step_dep | binary | threshold | 0.71347 | 0.99930 | 0.99937 | 0.99955 | 0.99962 | 0.99991 | 0.99990 | 1.00023 | 1.00046 |
| normal | kink_dep | cox | threshold | 0.50040 | 0.99978 | 0.99988 | 1.00011 | 1.00022 | 1.00128 | 1.00079 | 1.00224 | 1.00211 |
| normal | step_dep | cox | sigmoid | 0.61716 | 1.00105 | 1.00104 | 1.00108 | 1.00115 | 1.00135 | 1.00133 | 1.00137 | 1.00140 |
| normal | step_dep | cox | threshold | 0.52545 | 0.99974 | 0.99989 | 1.00018 | 1.00030 | 1.00127 | 1.00080 | 1.00219 | 1.00206 |

## Trace fraction removed, gamma target, K = 60, plugin

| exposures | design | outcome | link | output | input | both | both_spline4 | both_spline6 | both_spline10 | both_dspline6 | both_full6 | both_full10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | independent | continuous | sigmoid | — | — | — | — | — | — | — | — | — |
| normal | independent | binary | sigmoid | 0.99829 | 0.77721 | 0.99899 | 0.99909 | 0.99913 | 0.99919 | 0.99913 | 0.99922 | 0.99932 |
| normal | independent | continuous | threshold | — | — | — | — | — | — | — | — | — |
| normal | independent | binary | threshold | 0.99741 | 0.70721 | 0.99785 | 0.99796 | 0.99806 | 0.99819 | 0.99804 | 0.99816 | 0.99831 |
| t | independent | continuous | sigmoid | — | — | — | — | — | — | — | — | — |
| normal | independent | cox | threshold | 0.99637 | 0.47356 | 0.99674 | 0.99689 | 0.99701 | 0.99722 | 0.99698 | 0.99718 | 0.99745 |
| normal | independent | cox | sigmoid | 0.99803 | 0.64037 | 0.99844 | 0.99858 | 0.99863 | 0.99875 | 0.99867 | 0.99880 | 0.99899 |
| t | independent | continuous | threshold | — | — | — | — | — | — | — | — | — |
| t | independent | binary | sigmoid | 0.99850 | 0.69987 | 0.99924 | 0.99932 | 0.99934 | 0.99942 | 0.99937 | 0.99943 | 0.99951 |
| t | independent | binary | threshold | 0.99790 | 0.67384 | 0.99837 | 0.99848 | 0.99855 | 0.99868 | 0.99851 | 0.99866 | 0.99884 |
| uniform | independent | continuous | sigmoid | — | — | — | — | — | — | — | — | — |
| uniform | independent | continuous | threshold | — | — | — | — | — | — | — | — | — |
| t | independent | cox | sigmoid | 0.99829 | 0.52111 | 0.99864 | 0.99876 | 0.99888 | 0.99904 | 0.99893 | 0.99908 | 0.99924 |
| t | independent | cox | threshold | 0.99718 | 0.44249 | 0.99752 | 0.99768 | 0.99779 | 0.99809 | 0.99776 | 0.99800 | 0.99830 |
| uniform | independent | binary | sigmoid | 0.99862 | 0.62815 | 0.99921 | 0.99929 | 0.99931 | 0.99936 | 0.99930 | 0.99937 | 0.99947 |
| uniform | independent | binary | threshold | 0.99793 | 0.62127 | 0.99829 | 0.99839 | 0.99849 | 0.99859 | 0.99843 | 0.99861 | 0.99878 |
| skewed | independent | continuous | sigmoid | — | — | — | — | — | — | — | — | — |
| uniform | independent | cox | sigmoid | 0.99817 | 0.41793 | 0.99833 | 0.99869 | 0.99883 | 0.99897 | 0.99887 | 0.99899 | 0.99919 |
| uniform | independent | cox | threshold | 0.99737 | 0.41271 | 0.99753 | 0.99770 | 0.99781 | 0.99802 | 0.99782 | 0.99810 | 0.99834 |
| skewed | independent | continuous | threshold | — | — | — | — | — | — | — | — | — |
| skewed | independent | binary | sigmoid | 0.99833 | 0.80362 | 0.99899 | 0.99907 | 0.99911 | 0.99920 | 0.99912 | 0.99922 | 0.99933 |
| skewed | independent | binary | threshold | 0.99720 | 0.68572 | 0.99775 | 0.99788 | 0.99795 | 0.99818 | 0.99790 | 0.99807 | 0.99835 |
| normal | linear_dep | continuous | sigmoid | 0.91677 | 0.46216 | 0.98278 | 0.99955 | 0.99957 | 0.99961 | 0.99905 | 0.99963 | 0.99969 |
| normal | linear_dep | continuous | threshold | 0.49694 | 0.30028 | 0.50011 | 0.99955 | 0.99958 | 0.99961 | 0.97505 | 0.99961 | 0.99965 |
| skewed | independent | cox | sigmoid | 0.99807 | 0.65686 | 0.99855 | 0.99867 | 0.99873 | 0.99885 | 0.99873 | 0.99890 | 0.99904 |
| skewed | independent | cox | threshold | 0.99647 | 0.48922 | 0.99699 | 0.99718 | 0.99731 | 0.99754 | 0.99728 | 0.99749 | 0.99780 |
| normal | linear_dep | binary | sigmoid | 0.95060 | 0.61372 | 0.99026 | 0.99967 | 0.99968 | 0.99971 | 0.99939 | 0.99971 | 0.99975 |
| normal | linear_dep | binary | threshold | 0.52252 | 0.36309 | 0.52262 | 0.99964 | 0.99966 | 0.99968 | 0.97654 | 0.99967 | 0.99970 |
| normal | even_dep | continuous | sigmoid | 0.00000 | 0.00001 | 0.00001 | 0.99957 | 0.99959 | 0.99963 | 0.69032 | 0.99964 | 0.99970 |
| normal | even_dep | continuous | threshold | 0.02776 | 0.04018 | 0.38021 | 0.99955 | 0.99958 | 0.99961 | 0.88862 | 0.99961 | 0.99965 |
| normal | linear_dep | cox | sigmoid | 0.93402 | 0.46336 | 0.98613 | 0.99940 | 0.99942 | 0.99947 | 0.99912 | 0.99949 | 0.99957 |
| normal | even_dep | binary | sigmoid | 0.40420 | 0.31469 | 0.40448 | 0.99968 | 0.99969 | 0.99972 | 0.83980 | 0.99972 | 0.99976 |
| normal | even_dep | binary | threshold | 0.20879 | 0.20166 | 0.46457 | 0.99964 | 0.99966 | 0.99968 | 0.89560 | 0.99968 | 0.99970 |
| normal | linear_dep | cox | threshold | 0.84247 | 0.36140 | 0.84396 | 0.99935 | 0.99938 | 0.99942 | 0.99106 | 0.99941 | 0.99947 |
| normal | kink_dep | continuous | sigmoid | 0.00000 | 0.00001 | 0.00001 | 0.87664 | 0.96266 | 0.99805 | 0.86619 | 0.99697 | 0.99951 |
| normal | kink_dep | continuous | threshold | 0.05113 | 0.03331 | 0.47141 | 0.98983 | 0.99929 | 0.99961 | 0.82164 | 0.99960 | 0.99965 |
| normal | even_dep | cox | sigmoid | 0.41162 | 0.25051 | 0.49594 | 0.99953 | 0.99954 | 0.99958 | 0.99192 | 0.99960 | 0.99966 |
| normal | kink_dep | binary | sigmoid | 0.36823 | 0.28669 | 0.36849 | 0.91887 | 0.97331 | 0.99831 | 0.93378 | 0.99776 | 0.99960 |
| normal | kink_dep | binary | threshold | 0.20644 | 0.19489 | 0.52114 | 0.99363 | 0.99948 | 0.99969 | 0.83389 | 0.99967 | 0.99971 |
| normal | even_dep | cox | threshold | 0.26619 | 0.16490 | 0.55112 | 0.99942 | 0.99944 | 0.99948 | 0.98761 | 0.99947 | 0.99952 |
| normal | step_dep | continuous | sigmoid | 0.36738 | 0.09755 | 0.51741 | 0.75543 | 0.84451 | 0.91023 | 0.88875 | 0.92490 | 0.96566 |
| normal | kink_dep | cox | sigmoid | 0.41964 | 0.24620 | 0.48735 | 0.93077 | 0.97724 | 0.99844 | 0.99654 | 0.99787 | 0.99953 |
| normal | step_dep | continuous | threshold | 0.30155 | 0.00968 | 0.68799 | 0.83675 | 0.84752 | 0.91313 | 0.87764 | 0.93362 | 0.95362 |
| normal | step_dep | binary | sigmoid | 0.58414 | 0.35994 | 0.68882 | 0.85225 | 0.90247 | 0.94112 | 0.93221 | 0.95366 | 0.97713 |
| normal | step_dep | binary | threshold | 0.41081 | 0.17878 | 0.69941 | 0.87180 | 0.88395 | 0.93509 | 0.89730 | 0.94976 | 0.96538 |
| normal | kink_dep | cox | threshold | 0.30719 | 0.15931 | 0.63965 | 0.99012 | 0.99914 | 0.99946 | 0.97578 | 0.99944 | 0.99951 |
| normal | step_dep | cox | sigmoid | 0.53780 | 0.22287 | 0.73715 | 0.84722 | 0.88629 | 0.92877 | 0.91165 | 0.94072 | 0.97288 |
| normal | step_dep | cox | threshold | 0.54411 | 0.09688 | 0.84431 | 0.85904 | 0.86696 | 0.92328 | 0.91647 | 0.94111 | 0.95863 |

## Trace fraction removed, tangent target, K = 60, plugin

| exposures | design | outcome | link | output | input | both | both_spline4 | both_spline6 | both_spline10 | both_dspline6 | both_full6 | both_full10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | independent | continuous | sigmoid | 0.73888 | 0.99789 | 0.99790 | 0.99799 | 0.99802 | 0.99817 | 0.99809 | 0.99819 | 0.99840 |
| normal | independent | binary | sigmoid | 0.71438 | 0.99637 | 0.99638 | 0.99657 | 0.99662 | 0.99689 | 0.99674 | 0.99697 | 0.99733 |
| normal | independent | continuous | threshold | 0.68660 | 0.99603 | 0.99610 | 0.99631 | 0.99639 | 0.99675 | 0.99679 | 0.99722 | 0.99775 |
| normal | independent | binary | threshold | 0.67004 | 0.99402 | 0.99411 | 0.99440 | 0.99453 | 0.99509 | 0.99516 | 0.99582 | 0.99668 |
| t | independent | continuous | sigmoid | 0.64988 | 0.99661 | 0.99677 | 0.99691 | 0.99694 | 0.99713 | 0.99709 | 0.99710 | 0.99735 |
| normal | independent | cox | threshold | 0.41983 | 0.98651 | 0.98675 | 0.98722 | 0.98746 | 0.98921 | 0.98884 | 0.99103 | 0.99236 |
| normal | independent | cox | sigmoid | 0.55092 | 0.99225 | 0.99228 | 0.99242 | 0.99254 | 0.99324 | 0.99289 | 0.99335 | 0.99419 |
| t | independent | continuous | threshold | 0.65617 | 0.99233 | 0.99270 | 0.99454 | 0.99478 | 0.99530 | 0.99539 | 0.99608 | 0.99674 |
| t | independent | binary | sigmoid | 0.61906 | 0.99430 | 0.99446 | 0.99472 | 0.99476 | 0.99512 | 0.99504 | 0.99506 | 0.99556 |
| t | independent | binary | threshold | 0.63240 | 0.98940 | 0.98973 | 0.99178 | 0.99203 | 0.99288 | 0.99306 | 0.99429 | 0.99533 |
| uniform | independent | continuous | sigmoid | 0.58410 | 0.99426 | 0.99536 | 0.99606 | 0.99614 | 0.99651 | 0.99629 | 0.99658 | 0.99707 |
| uniform | independent | continuous | threshold | 0.60297 | 0.98357 | 0.98548 | 0.99251 | 0.99317 | 0.99405 | 0.99401 | 0.99551 | 0.99661 |
| t | independent | cox | sigmoid | 0.42424 | 0.98866 | 0.98883 | 0.98895 | 0.98900 | 0.98973 | 0.98954 | 0.98957 | 0.99064 |
| t | independent | cox | threshold | 0.38824 | 0.98046 | 0.98130 | 0.98398 | 0.98436 | 0.98574 | 0.98563 | 0.98762 | 0.98974 |
| uniform | independent | binary | sigmoid | 0.52451 | 0.99076 | 0.99179 | 0.99281 | 0.99292 | 0.99355 | 0.99317 | 0.99372 | 0.99479 |
| uniform | independent | binary | threshold | 0.55856 | 0.97841 | 0.97982 | 0.98848 | 0.98937 | 0.99071 | 0.99093 | 0.99321 | 0.99487 |
| skewed | independent | continuous | sigmoid | 0.71160 | 0.96359 | 0.96540 | 0.99355 | 0.99681 | 0.99836 | 0.99820 | 0.99835 | 0.99863 |
| uniform | independent | cox | sigmoid | 0.32329 | 0.98325 | 0.98437 | 0.98535 | 0.98559 | 0.98661 | 0.98606 | 0.98689 | 0.98907 |
| uniform | independent | cox | threshold | 0.34365 | 0.96676 | 0.97083 | 0.97929 | 0.98047 | 0.98249 | 0.98287 | 0.98544 | 0.98917 |
| skewed | independent | continuous | threshold | 0.62254 | 0.95300 | 0.96299 | 0.97537 | 0.98094 | 0.98733 | 0.99673 | 0.99769 | 0.99757 |
| skewed | independent | binary | sigmoid | 0.68718 | 0.94859 | 0.95040 | 0.99204 | 0.99551 | 0.99721 | 0.99703 | 0.99720 | 0.99766 |
| skewed | independent | binary | threshold | 0.60599 | 0.94246 | 0.95252 | 0.96830 | 0.97468 | 0.98258 | 0.99492 | 0.99642 | 0.99619 |
| normal | linear_dep | continuous | sigmoid | 0.69749 | 0.99745 | 0.99747 | 0.99757 | 0.99761 | 0.99779 | 0.99769 | 0.99782 | 0.99807 |
| normal | linear_dep | continuous | threshold | 0.64889 | 0.99552 | 0.99560 | 0.99585 | 0.99594 | 0.99636 | 0.99639 | 0.99688 | 0.99747 |
| skewed | independent | cox | sigmoid | 0.53945 | 0.96405 | 0.96543 | 0.98799 | 0.99212 | 0.99425 | 0.99409 | 0.99434 | 0.99520 |
| skewed | independent | cox | threshold | 0.39660 | 0.93351 | 0.95132 | 0.96144 | 0.96936 | 0.97868 | 0.98988 | 0.99261 | 0.99266 |
| normal | linear_dep | binary | sigmoid | 0.69287 | 0.99595 | 0.99598 | 0.99620 | 0.99625 | 0.99654 | 0.99638 | 0.99663 | 0.99703 |
| normal | linear_dep | binary | threshold | 0.64160 | 0.99348 | 0.99357 | 0.99392 | 0.99405 | 0.99466 | 0.99474 | 0.99546 | 0.99639 |
| normal | even_dep | continuous | sigmoid | 0.73886 | 0.99787 | 0.99788 | 0.99799 | 0.99802 | 0.99817 | 0.99808 | 0.99819 | 0.99840 |
| normal | even_dep | continuous | threshold | 0.72393 | 0.99595 | 0.99603 | 0.99625 | 0.99633 | 0.99670 | 0.99673 | 0.99718 | 0.99771 |
| normal | linear_dep | cox | sigmoid | 0.55084 | 0.99194 | 0.99199 | 0.99213 | 0.99227 | 0.99299 | 0.99263 | 0.99310 | 0.99398 |
| normal | even_dep | binary | sigmoid | 0.71435 | 0.99633 | 0.99635 | 0.99657 | 0.99662 | 0.99689 | 0.99672 | 0.99697 | 0.99733 |
| normal | even_dep | binary | threshold | 0.69835 | 0.99382 | 0.99392 | 0.99424 | 0.99437 | 0.99495 | 0.99501 | 0.99570 | 0.99658 |
| normal | linear_dep | cox | threshold | 0.36641 | 0.98521 | 0.98549 | 0.98602 | 0.98629 | 0.98821 | 0.98780 | 0.99019 | 0.99165 |
| normal | kink_dep | continuous | sigmoid | 0.73886 | 0.99787 | 0.99788 | 0.99798 | 0.99801 | 0.99817 | 0.99808 | 0.99819 | 0.99840 |
| normal | kink_dep | continuous | threshold | 0.73273 | 0.99597 | 0.99604 | 0.99626 | 0.99634 | 0.99671 | 0.99674 | 0.99718 | 0.99772 |
| normal | even_dep | cox | sigmoid | 0.57052 | 0.99217 | 0.99219 | 0.99237 | 0.99250 | 0.99320 | 0.99285 | 0.99331 | 0.99416 |
| normal | kink_dep | binary | sigmoid | 0.71435 | 0.99634 | 0.99636 | 0.99656 | 0.99661 | 0.99689 | 0.99673 | 0.99697 | 0.99733 |
| normal | kink_dep | binary | threshold | 0.70744 | 0.99385 | 0.99393 | 0.99424 | 0.99436 | 0.99494 | 0.99500 | 0.99569 | 0.99658 |
| normal | even_dep | cox | threshold | 0.47853 | 0.98598 | 0.98623 | 0.98674 | 0.98699 | 0.98881 | 0.98842 | 0.99069 | 0.99208 |
| normal | step_dep | continuous | sigmoid | 0.74706 | 0.99780 | 0.99781 | 0.99791 | 0.99795 | 0.99810 | 0.99802 | 0.99813 | 0.99834 |
| normal | kink_dep | cox | sigmoid | 0.56777 | 0.99221 | 0.99223 | 0.99238 | 0.99252 | 0.99322 | 0.99288 | 0.99333 | 0.99418 |
| normal | step_dep | continuous | threshold | 0.73596 | 0.99601 | 0.99610 | 0.99631 | 0.99639 | 0.99675 | 0.99679 | 0.99722 | 0.99774 |
| normal | step_dep | binary | sigmoid | 0.72987 | 0.99631 | 0.99633 | 0.99654 | 0.99659 | 0.99686 | 0.99671 | 0.99694 | 0.99730 |
| normal | step_dep | binary | threshold | 0.70967 | 0.99401 | 0.99410 | 0.99441 | 0.99453 | 0.99509 | 0.99516 | 0.99582 | 0.99668 |
| normal | kink_dep | cox | threshold | 0.49345 | 0.98610 | 0.98631 | 0.98678 | 0.98704 | 0.98884 | 0.98845 | 0.99072 | 0.99210 |
| normal | step_dep | cox | sigmoid | 0.61171 | 0.99222 | 0.99227 | 0.99242 | 0.99256 | 0.99324 | 0.99290 | 0.99335 | 0.99419 |
| normal | step_dep | cox | threshold | 0.51838 | 0.98644 | 0.98674 | 0.98721 | 0.98745 | 0.98921 | 0.98882 | 0.99100 | 0.99234 |

## Perpendicular slopes (11.2), mean over seeds

| design | outcome | fixed | output | input | both | both_spline4 | both_spline6 | both_spline10 | both_dspline6 | both_full6 | both_full10 | both_shape |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| even_dep | binary | -0.5013 | -0.5013 | -0.5013 | -0.5013 | 3.578e-14 | 4.583e-16 | 1.023e-15 | -0.1718 | -2.118e-14 | -1.762e-14 | 1.118e-16 |
| even_dep | continuous | -0.6006 | -0.6006 | -0.6006 | -0.6006 | 1.125e-14 | 1.142e-17 | 1.567e-15 | -0.2464 | 1.259e-14 | -3.53e-14 | -9.763e-17 |
| even_dep | cox | -0.5564 | -0.5448 | -0.5509 | -0.4897 | -1.787e-15 | 1.925e-15 | 2.439e-15 | -0.01071 | 1.988e-13 | 4.048e-12 | 1.343e-16 |
| kink_dep | binary | -0.5564 | -0.5564 | -0.5564 | -0.5564 | -0.1007 | -0.0341 | -0.001896 | -0.08227 | -0.002617 | -0.0002434 | 6.343e-17 |
| kink_dep | continuous | -0.6004 | -0.6004 | -0.6004 | -0.6004 | -0.1083 | -0.03397 | -0.001512 | -0.1157 | -0.002538 | -0.0001879 | 2.416e-16 |
| kink_dep | cox | -0.5586 | -0.5422 | -0.5567 | -0.4979 | -0.08986 | -0.03012 | -0.001574 | -0.004174 | -0.002352 | -0.000195 | 1.893e-16 |
| linear_dep | binary | -0.4066 | -0.05463 | -0.2684 | -0.01082 | 7.971e-16 | -5.925e-16 | -3.133e-16 | -0.0003234 | -1.451e-13 | 1.403e-14 | -6.725e-17 |
| linear_dep | continuous | -0.5847 | -0.07154 | -0.3754 | -0.015 | -1.066e-15 | 8.429e-16 | -9.061e-16 | -0.0004584 | -1.752e-14 | 6.542e-14 | 3.91e-17 |
| linear_dep | cox | -0.3364 | -0.06741 | -0.2855 | -0.01408 | -3.228e-16 | 2.248e-15 | -3.013e-15 | -0.0003814 | 5.612e-14 | 1.11e-12 | 7.952e-17 |
| step_dep | binary | -0.4794 | -0.3895 | -0.4679 | -0.3121 | -0.1696 | -0.1194 | -0.07823 | -0.08789 | -0.06458 | -0.03834 | 6.679e-17 |
| step_dep | continuous | -0.5967 | -0.4379 | -0.5588 | -0.3584 | -0.209 | -0.1435 | -0.09115 | -0.1086 | -0.07906 | -0.04461 | -2.504e-15 |
| step_dep | cox | -0.6175 | -0.5165 | -0.6173 | -0.345 | -0.2259 | -0.1784 | -0.1224 | -0.1455 | -0.106 | -0.06053 | -1.169e-16 |

## Validation

126 of 168 checks passed.

- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "sigmoid", "arm": "output", "K": "60", "estimator": "plugin", "quadrature": 0.999364267, "mc": 0.998289191628077, "mcse": 5.5307221690334605e-05, "deviation": -0.0010750753719229733, "z": -19.43824583961793}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "sigmoid", "arm": "output", "K": "120", "estimator": "plugin", "quadrature": 0.999364267, "mc": 0.9972456916810696, "mcse": 0.00013041845801629596, "deviation": -0.002118575318930449, "z": -16.24444385522278}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "sigmoid", "arm": "input", "K": "60", "estimator": "jackknife", "quadrature": 0.7771578086, "mc": 0.7780532628899266, "mcse": 0.00018292859724224474, "deviation": 0.000895454289926545, "z": 4.895102807467178}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "sigmoid", "arm": "input", "K": "120", "estimator": "jackknife", "quadrature": 0.7771578086, "mc": 0.7780885417342173, "mcse": 0.00017039413601403926, "deviation": 0.0009307331342172098, "z": 5.46223688202817}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "sigmoid", "arm": "input", "K": "120", "estimator": "plugin", "quadrature": 0.7771578086, "mc": 0.7764024316018925, "mcse": 8.122555714958135e-05, "deviation": -0.0007553769981075709, "z": -9.299745358674517}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "sigmoid", "arm": "both", "K": "60", "estimator": "plugin", "quadrature": 0.999986821, "mc": 0.9989905142766528, "mcse": 4.470346212395188e-05, "deviation": -0.0009963067233472733, "z": -22.287014830859317}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "sigmoid", "arm": "both", "K": "120", "estimator": "plugin", "quadrature": 0.999986821, "mc": 0.997946280399757, "mcse": 0.00012298805417910804, "deviation": -0.002040540600243057, "z": -16.591372339881147}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "threshold", "arm": "output", "K": "60", "estimator": "plugin", "quadrature": 0.9996259281, "mc": 0.9974146123147406, "mcse": 0.00011299905062080671, "deviation": -0.002211315785259349, "z": -19.569330654643355}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "threshold", "arm": "output", "K": "120", "estimator": "plugin", "quadrature": 0.9996259281, "mc": 0.995249536564102, "mcse": 0.0002548649732072242, "deviation": -0.004376391535897972, "z": -17.17141230050329}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "threshold", "arm": "both", "K": "60", "estimator": "plugin", "quadrature": 0.9999957422, "mc": 0.9978463646249676, "mcse": 0.00011446948917250839, "deviation": -0.0021493775750324184, "z": -18.77686002244015}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "binary", "link": "threshold", "arm": "both", "K": "120", "estimator": "plugin", "quadrature": 0.9999957422, "mc": 0.9956803515754361, "mcse": 0.00025541194692326835, "deviation": -0.004315390624563875, "z": -16.89580568390686}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "sigmoid", "arm": "output", "K": "60", "estimator": "plugin", "quadrature": 0.9996373856, "mc": 0.9980316380565686, "mcse": 5.4390417073739856e-05, "deviation": -0.0016057475434314572, "z": -29.52261868583327}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "sigmoid", "arm": "output", "K": "120", "estimator": "plugin", "quadrature": 0.9996373856, "mc": 0.9963924297932601, "mcse": 0.00017528022667507952, "deviation": -0.003244955806739891, "z": -18.51295989453009}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "sigmoid", "arm": "input", "K": "60", "estimator": "jackknife", "quadrature": 0.6389060849, "mc": 0.6413902096254561, "mcse": 0.00018196647034405948, "deviation": 0.002484124725456116, "z": 13.651551963167556}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "sigmoid", "arm": "input", "K": "60", "estimator": "plugin", "quadrature": 0.6389060849, "mc": 0.640366109246075, "mcse": 0.0001319944308136177, "deviation": 0.0014600243460749507, "z": 11.06125718392296}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "sigmoid", "arm": "input", "K": "120", "estimator": "jackknife", "quadrature": 0.6389060849, "mc": 0.6414454656542004, "mcse": 0.00033184495519168435, "deviation": 0.002539380754200349, "z": 7.6523108592490745}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "sigmoid", "arm": "both", "K": "60", "estimator": "plugin", "quadrature": 0.9999500205, "mc": 0.9984379671510314, "mcse": 4.555875178945016e-05, "deviation": -0.001512053348968645, "z": -33.18908639017596}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "sigmoid", "arm": "both", "K": "120", "estimator": "plugin", "quadrature": 0.9999500205, "mc": 0.9967980948169023, "mcse": 0.00018208717960463002, "deviation": -0.003151925683097745, "z": -17.309981350370695}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "threshold", "arm": "output", "K": "60", "estimator": "plugin", "quadrature": 0.9997341436, "mc": 0.9963696001008252, "mcse": 8.869335989212215e-05, "deviation": -0.00336454349917481, "z": -37.93455906132216}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "threshold", "arm": "output", "K": "120", "estimator": "plugin", "quadrature": 0.9997341436, "mc": 0.993025836013271, "mcse": 0.00036734800990276896, "deviation": -0.006708307586729023, "z": -18.261450738509794}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "threshold", "arm": "both", "K": "60", "estimator": "plugin", "quadrature": 0.9999950015, "mc": 0.9967399855761588, "mcse": 0.00012113317862195523, "deviation": -0.0032550159238411425, "z": -26.87138206782906}
- FAILED: {"check": "gamma trace fraction vs rank.csv", "outcome": "cox", "link": "threshold", "arm": "both", "K": "120", "estimator": "plugin", "quadrature": 0.9999950015, "mc": 0.993395003486578, "mcse": 0.0004081860150957403, "deviation": -0.006599998013421926, "z": -16.169093916345695}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "independent", "outcome": "binary", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9891380320194575, "mcse": 0.0006096163641520493}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "independent", "outcome": "cox", "link": "threshold", "K": 60, "estimator": "plugin", "mc": 0.9867453472053537, "mcse": 0.0011383581961170576}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "independent", "outcome": "cox", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9751331252569945, "mcse": 0.00041846596601490536}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "independent", "outcome": "cox", "link": "sigmoid", "K": 120, "estimator": "plugin", "mc": 0.9836402196790686, "mcse": 0.0005361443302328045}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "linear_dep", "outcome": "binary", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9881812457886968, "mcse": 0.0006761374400605355}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "linear_dep", "outcome": "cox", "link": "sigmoid", "K": 120, "estimator": "plugin", "mc": 0.9830323937298254, "mcse": 0.0005662141235288739}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "even_dep", "outcome": "binary", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9888091857598672, "mcse": 0.0006129964757632436}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "linear_dep", "outcome": "cox", "link": "threshold", "K": 60, "estimator": "plugin", "mc": 0.9854924477478021, "mcse": 0.0012698232228311084}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "linear_dep", "outcome": "cox", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9728325359153757, "mcse": 0.00042885759875366974}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "even_dep", "outcome": "cox", "link": "sigmoid", "K": 120, "estimator": "plugin", "mc": 0.9835073760685252, "mcse": 0.0005109130634875526}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "kink_dep", "outcome": "binary", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9888162384461556, "mcse": 0.0006109953299186446}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "even_dep", "outcome": "cox", "link": "threshold", "K": 60, "estimator": "plugin", "mc": 0.986233224716582, "mcse": 0.0011897890736201552}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "even_dep", "outcome": "cox", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9741902154320122, "mcse": 0.00043010523561911825}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "kink_dep", "outcome": "cox", "link": "sigmoid", "K": 120, "estimator": "plugin", "mc": 0.983580169606856, "mcse": 0.0005025604221689543}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "step_dep", "outcome": "binary", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9891337378418082, "mcse": 0.0006050606792437535}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "kink_dep", "outcome": "cox", "link": "threshold", "K": 60, "estimator": "plugin", "mc": 0.9863141204479251, "mcse": 0.0011738595690126649}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "kink_dep", "outcome": "cox", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9743089104150822, "mcse": 0.00043893538788515184}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "step_dep", "outcome": "cox", "link": "sigmoid", "K": 120, "estimator": "plugin", "mc": 0.9836277226851387, "mcse": 0.0005228125944847833}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "step_dep", "outcome": "cox", "link": "threshold", "K": 60, "estimator": "plugin", "mc": 0.9867446949927964, "mcse": 0.0011876399231815235}
- FAILED: {"check": "tangent target removal under both >= 99%", "design": "step_dep", "outcome": "cox", "link": "threshold", "K": 120, "estimator": "plugin", "mc": 0.9750995943163971, "mcse": 0.0003649339732786769}
