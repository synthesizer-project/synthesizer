Creating Grids
**************

Advanced users can create their own `synthesizer grids <../emission_grids/grids.rst>`_. These can be intrinsic grids of stellar emission, generated from stellar population synthesis models, or grids post-processed through photoionisation codes such as `cloudy <https://gitlab.nublado.org/cloudy/cloudy>`_.

The code for creating custom grids is contained in a separate repository, `syncretize <https://github.com/synthesizer-project/syncretize>`_.
You will need a working installation of synthesizer for these scripts to work, as well as other dependencies for specific codes (e.g. CLOUDY, python-FSPS, RELAGN). 

Grids should follow the naming convention where possible, see the conventions for :ref:`SPS grids <sps-grid-naming>` and :ref:`AGN grids <agn-grid-naming>`.

Please see `Abundances <abundances.ipynb>`_ for details on how to modify the chemical abundance pattern of gas, stars and dust using the ``abundances`` object, and use this when running `cloudy`.


Running your own grids 
--------------------------

Here we will show how to create an incident grid using synthesizer. These incident grids are often used as inputs to photoionisation codes like Cloudy, but are also useful in their own right for understanding the intrinsic properties of stellar populations.

Firstly, choose the grid you want to create, e.g. BC03, maraston05, FSPS, or RELAGN and find the corresponding script within the `syncretize` repository (under `src/syncretize/incident/sps` for stellar models and `src/syncretize/incident/blackholes` for AGN models).
To create the grid, you need to specify where you want to place the raw data files from the model (`--input-dir`), and where you would like the grid file to be created (`--grid-dir`), e.g. from the syncretize repository root:

.. code-block:: bash

   python src/syncretize/incident/sps/bc03/generate_incident_grid.py --input-dir /home/dir/data/synthesizer_data/input_files --grid-dir /home/dir/data/synthesizer_data/grids

Some of the scripts to create grids have special requirements. For example, to create the BC03-2016 grid you need a working fortran compiler to convert the binary files into ascii, and you can check this is available by running `which gfortran` at the command line.

Many of the scripts have the ability to download the original model data files by adding the command `--download`.
Unfortunately, the data for BPASS needs to be downloaded separately from the `BPASS website <https://bpass.auckland.ac.nz/index.html>`_.
To create the FSPS grid, the `python-fsps` package needs to be installed; details of how to do this can be found `here <https://dfm.io/python-fsps/current/installation/>`__. 

After creating a grid, there is also the option of creating a grid of a reduced size. For example, you can restrict the maximum age of the grid:  

.. code-block:: bash
   
   python src/syncretize/incident/create_reduced_grid.py --grid-dir /home/dir/data/synthesizer_data/grids --original-grid maraston13_kroupa --max-age 1e7
 

where here the maximum age was set to :math:`10^7` years (the maximum age is given in years).

To create the RELAGN (or AGNSED or QSOSED) grid, the `RELAGN` package and its dependencies need to be installed; details of how to do this can be found `here <https://github.com/scotthgn/RELAGN.git>`__. The axes parameters are fed through a configuration file, and example YAML files are kept in each model's folder in syncretize, e.g. `src/syncretize/incident/blackholes/relagn/relagn.yaml`. You can modify this file to change the axes parameters. From the syncretize repository root, create the grid with:

.. code-block:: bash

   python src/syncretize/incident/blackholes/relagn/generate_incident_grid.py --grid-dir /home/dir/data/synthesizer_data/grids --config-file src/syncretize/incident/blackholes/relagn/relagn.yaml

Running a grid through Cloudy
-----------------------------

Here we will now show how to create input files for the photoionisation code Cloudy. Details on Cloudy, and how to install it, can be found on the `Cloudy website <https://gitlab.nublado.org/cloudy/cloudy/-/wikis/home>`_.

Within `src/syncretize/cloudy/params` in the syncretize repo are a variety of parameter files that can be used to configure Cloudy, such as the ionisation parameter and hydrogen density. To use our standard approach, where we allow the ionisation parameter to vary with the input ionizing source, normalised to some reference value, the `c23.01-sps.yaml` parameter file is the most appropriate. Alternatively, `c23.01-sps-fixed.yaml` can be used for fixed ionisation parameters.

The Cloudy scripts look for the parameter files (and the line list) relative to their own directory, so they must be run from `src/syncretize/cloudy`. To create input files with varying parameter values, we can do something like this: 

.. code-block:: bash
   
   cd src/syncretize/cloudy
   python create_cloudy_input_grid.py --grid-dir /home/dir/data/synthesizer_data/grids --cloudy-output-dir /home/dir/data/synthesizer_data/cloudy --incident-grid maraston11_kroupa --cloudy-paramfile c23.01-sps --cloudy-paramfile-extra test_suite/reference_ionisation_parameter --verbose


Then, using the method of your choice, you can run the created input files through Cloudy. `create_cloudy_input_grid.py` can also write a job submission script for some HPC systems with `--machine` (see `src/syncretize/cloudy/submission_scripts.py` for the systems supported). This also needs the path to your Cloudy executable, given with `--cloudy-executable-path`, and the script must be submitted from `src/syncretize/cloudy`.

Once these have been run through Cloudy, we can use the outputs from Cloudy to create a new grid, containing the post-processed spectra and line emission:

.. code-block:: bash
   
   python create_synthesizer_grid.py --grid-dir /home/dir/data/synthesizer_data/grids --cloudy-output-dir /home/dir/data/synthesizer_data/cloudy --incident-grid maraston11_kroupa --cloudy-paramfile c23.01-sps --cloudy-paramfile-extra test_suite/reference_ionisation_parameter
