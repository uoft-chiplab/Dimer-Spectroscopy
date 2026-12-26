# Fast-Contact-Dimer-Spectroscopy
This is a self-contained repository for all code associated with the fast contact dimer spectroscopy project.

Note: Code in the Figures/ folder must be run from the main directory.

The summary folder is a cleaned up version of the data analysis used for the paper _. To run all of this code you need to use 

## Saved dimer results are out of date (2026-12-25)
The dimer 1/e saturation value in the scripts changed from 5211(216) kHz^2 (ratio transfer method) to 5462(314) kHz^2 (state b loss, weighted average; see clockshift/rf_saturation_analysis/dimer_saturation_curves.py). This lowers the dimer transfer and spectral weight by about 1%. The saved results have not been regenerated yet.

These files still use 5211:
- clockshift/4shot_results_testing.pkl
- Summary/Data/4shot_results_testing.pkl
- Figures/data/Fig3/4shot_results_testing.csv (read by Figures/Fig3.py)

These are also from before the change, but do not record which value they used:
- clockshift/4shot_results.pkl
- clockshift/4shot_analysis_results_97_testing.xlsx and the 4shot_analysis_results files in clockshift/analysis_results/
- clockshift/manuscript/manuscript_data/4shot_results_testing.pkl (read by create_manuscript_figures.py and create_manuscript_figures_2.py)

To regenerate, set `Save = True` in clockshift/HFT_dimer_bg_analysis.py and run it, then set it back to `False`. This only updates the pickle and 97_testing spreadsheet in clockshift/, and the spectral weight PDF. Summary/Manuscript_Figs/Fig3.py does the same for the pickle in Summary/Data/. The copies in Figures/data/ and manuscript_data/ have to be updated separately. Remove this note once everything is updated.

General files:
To use data_class.py:
#to use fit example:
	Data("filename").fit(fit_func=One you want, names=['x','y'])
#to use multiplot ex:
	Data(“filename”).multiplot(fit_func, names=[‘x’,’y’],avg=’x’)
#to use avg data 
	Data("filename",average_by='x')
#to exclude by a certain x value 	
	Data("filename",exclude_range=#,exclude_range_x='x')

To see an ac dimer fit with the convolved lineshipe use acdimer_lineshape_fit_pulseconvolve_FDgauss.py. 
To plot Fig.1 use Fig1.py. 
To plot Fig.2 use Fig2.py. 

