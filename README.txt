======================================================================
 SMART HOSPITAL INTRUSION DETECTION SYSTEM (IoMT-IDS)
 Wan Zhong Xuan (23136781), Sunway University
 Final-year project (CP2). Supervisor: Dr. David Olayemi Alebiosu
======================================================================

WHAT IS THIS?
-------------
A computer program that acts like a security guard for a hospital network.

It looks at records of network traffic and decides, for each one, whether
it is normal or an attack, and which of 18 kinds of attack it is. It only
raises alerts. It never blocks traffic.

The "brain" is a small neural network (1D-CNN + BiLSTM). It learned from
CICIoMT2024, a public collection of traffic recorded from medical devices.

There are three things you can do with it:

  PART A  See it working             no dataset needed      START HERE
  PART B  Check the report's numbers no retraining
  PART C  Repeat the whole project   needs the dataset, about 12 hours


======================================================================
 BEFORE YOU START (do this once, in VS Code)
======================================================================

You need:
  - A Windows PC with an internet connection
  - Visual Studio Code, from https://code.visualstudio.com/
  - Python 3.12 or 3.13, 64-bit, from https://www.python.org/downloads/
    Other versions will NOT work: 3.11 is too old and 3.14 is too new.

Step 1. DOWNLOAD AND UNZIP THE PROJECT
        On the GitHub page, click the green  Code  button, then
        "Download ZIP". Right-click the downloaded file, choose
        "Extract All..." and extract it to  C:\
        Use a short path like this, and not a OneDrive folder. (Very long
        folder paths can make the installation fail.)

Step 2. OPEN IT IN VS CODE
        Open VS Code. Click  File > Open Folder...  and choose the
        folder you extracted. If VS Code asks "Do you trust the authors of
        the files in this folder?", click "Yes, I trust the authors".

        Check: the list on the left must show config.py and README.txt
        directly. If you only see another folder, you opened the wrong
        level: open that inner folder instead.

Step 3. ADD THE PYTHON EXTENSION
        Press Ctrl+Shift+X, search for  Python , and install the one
        published by Microsoft.

Step 4. OPEN THE TERMINAL
        Click  Terminal > New Terminal . A panel opens at the bottom.
        Its last line should end with the project folder's name and  >
        Every command in this guide is typed there, followed by Enter.

Step 5. CREATE A PRIVATE SPACE FOR THE PROJECT'S TOOLS

            py -3.12 -m venv venv

        (If you installed Python 3.13, type 3.13 instead of 3.12.)
        A new folder called "venv" appears on the left. If VS Code asks
        whether to use the new environment for this folder, click "Yes".

Step 6. INSTALL THE TOOLS
        This is a large download and can take 20 minutes:

            venv\Scripts\python -m pip install -r requirements.txt

        It is finished when you can type again and the last lines say
        "Successfully installed ...". A "new release of pip" notice is
        harmless.

Step 7. TELL VS CODE TO USE THEM
        Press Ctrl+Shift+P, type  Python: Select Interpreter , press
        Enter, and choose the entry that contains  venv .

Next time, you only need Step 2 and Step 4.

macOS or Linux: use  python3.12 -m venv venv , then type
venv/bin/python  wherever this guide says  venv\Scripts\python , and use
/ instead of \ in file names.


======================================================================
 PART A - SEE IT WORKING (the dashboard)
======================================================================

Step 1. In the VS Code terminal, type:

            venv\Scripts\python -m streamlit run dashboard\app.py

        If it asks for an email address, just press Enter. (The Run
        button does not work for this file. Use the command.)

Step 2. Your web browser opens the dashboard. If it does not, open
        http://localhost:8501 yourself.

Step 3. On the left, switch on "Stream traffic".
        The first update can take about 15 seconds. After that the
        numbers move about twice a second.

What you will see:
  Flows analysed            how many traffic records have been checked
  Attack flows              how many of them look like attacks
  Alert rate                attack flows as a share of all flows
  Accuracy vs ground truth  how often the guard was right
  Inference / flow          time taken to check one record
  Alerts raised             alerts above the confidence threshold
  Alert feed                newest alerts, with type, severity, confidence

What the controls do:
  Detector                  small gateway model, or full-size model
  Records per refresh       how fast the traffic is replayed
  Alert confidence          how sure the guard must be before an alert
  threshold                 is shown (applies to new traffic)
  Shuffle traffic           mixes the different kinds of traffic together
                            (changing this or the detector starts again
                            from zero)
  Reset                     starts again from zero

To stop: click inside the VS Code terminal and press Ctrl+C.

WHY IS THE ACCURACY HERE NOT 99.15%?
The project includes a small sample of 31,753 test records so that the
dashboard works straight away. Rare, difficult attacks were deliberately
made more common in that sample, so expect about 98%. The report's 99.15%
comes from the full test set of 1,614,182 records. Most records in both
are attacks, so a screen full of alerts is normal.


======================================================================
 PART B - CHECK THE REPORT'S NUMBERS
======================================================================

In the VS Code terminal, type:

            venv\Scripts\python check_results.py

Or open check_results.py from the list on the left and click the Run
button (the triangle at the top right).

This recalculates every score from the saved results and compares it with
the report. You should see OK on every line, and at the end:
"Everything matches the report."

If you have done Steps 1 and 2 of Part C, it also runs the saved models on
all 1,614,182 test records and compares again (Random Forest is skipped,
because its files are too large to include). This longer check takes about
25 minutes. Nothing is retrained and no file is changed.

Main results (accuracy / macro F1, in %):

  Model                      2 classes      6 classes      19 classes
  -------------------------------------------------------------------
  Logistic Regression      99.63 / 95.87  99.40 / 88.77  98.74 / 77.63
  Random Forest            99.80 / 97.78  99.74 / 91.45  99.19 / 87.31
  XGBoost                  99.87 / 98.61  99.77 / 92.06  99.57 / 91.93
  MLP                      99.70 / 96.54  99.67 / 90.88  98.95 / 83.76
  Proposed CNN + BiLSTM    99.85 / 98.31  99.73 / 91.64  99.15 / 84.56

  Accuracy = the share of all records the model got right.
  Macro F1 = a stricter score in which every class counts equally, so
             rare attacks matter as much as common ones.

XGBoost and Random Forest score higher on 19 classes. The proposed model's
advantage over them is size and speed: 234 KB, and about 57 millionths of
a second per record on the 2-core computer used in the report.


======================================================================
 PART C - REPEAT THE WHOLE PROJECT
======================================================================

Your new results go into a separate folder called "rerun", so the
original results cannot be overwritten.

Step 1. Get the CICIoMT2024 dataset from the Canadian Institute for
        Cybersecurity (University of New Brunswick). You need the
        Wi-Fi and MQTT CSV files. Put them here:

            data\raw\train\     51 files
            data\raw\test\      21 files

        Do not rename the files. The program reads the type of attack
        from each file name.

Step 2. Prepare the data:

            venv\Scripts\python src\data.py

        The last line should be exactly:
        train 401,197 | val 70,800 | test 1,614,182 | features 44

Step 3. Try everything quickly on made-up data first:

            venv\Scripts\python run_all.py --quick

        This takes about 15 minutes and only proves that every step
        runs. Its scores mean nothing.

Step 4. Run the real thing:

            venv\Scripts\python run_all.py

        This took about 12 hours on the 2-core computer used in the
        report. No graphics card is needed. If it is interrupted, type
        the same command again and it continues.

WILL I GET EXACTLY THE SAME NUMBERS?
  - Preparing the data: yes, exactly.
  - Testing the saved models: yes, apart from tiny rounding differences.
  - Training again from zero: close, but not identical. Different
    processors round numbers slightly differently, and that adds up
    during training. The report measured how much the proposed model
    varies between runs: 84.38 +/- 0.96 % macro F1.
  - Speed and training time: these depend on your computer.


======================================================================
 IF SOMETHING GOES WRONG
======================================================================

"py is not recognized"
    Python is not installed. Install version 3.12 or 3.13 from python.org,
    then close VS Code and open it again.

"No matching distribution found for xgboost" (or tensorflow)
    Wrong Python version. Delete the venv folder and repeat Steps
    5 to 7 of "Before you start" with Python 3.12 or 3.13.

"The term 'venv\Scripts\python' is not recognized", or "can't open file"
    The terminal is in the wrong folder, or Step 5 was skipped. The line
    you type on must end with the project folder's name. If it does not,
    repeat Step 2.

"Activate.ps1 cannot be loaded because running scripts is disabled"
    Harmless. VS Code tried an optional shortcut that Windows blocks. The
    commands in this guide work without it.

"No module named ..."
    The wrong Python was used. Type the command exactly as shown, starting
    with  venv\Scripts\python . For the Run button, repeat Step 7.

"No CICIoMT2024 CSVs found" or "Dataset not found"
    The dataset files are not in data\raw\train and data\raw\test.

"Port 8501 is already in use"
    Another dashboard is open. Stop it with Ctrl+C, or add
    --server.port 8502  to the end of the command.

The computer becomes very slow, or "MemoryError"
    Close other programs. Repeating the project needs about 7 GB of
    memory. Part A needs far less.

Messages about "oneDNN", "GPU" or "tf.lite.Interpreter is deprecated"
    These are harmless. Ignore them.


======================================================================
 WHAT IS IN EACH FOLDER?
======================================================================

  README.txt             this guide
  requirements.txt       the list of tools to install
  config.py              every setting, in one place
  run_all.py             runs every step in order
  check_results.py       compares results with the report

  src\                   the program itself
    data.py                1. cleans and prepares the dataset
    train_baselines.py     2. trains the four comparison models
    train_dl.py            3. trains the proposed model and its variants
    models.py                 the design of the neural networks
    quantize.py            4. shrinks the model for small devices
    extra_experiments.py   5. Figure 4.2 and Table 4.9
    evaluate.py               calculates the scores
    make_figures.py        6. draws the result charts
    make_method_figures.py    draws the diagrams for Chapter 3

  dashboard\app.py       the live dashboard
  models\                the trained models
  data\demo\             the small sample used by the dashboard
  results\               every score in the report (overview: summary.csv)
  figures\               every chart in the report
  tests\                 makes the small made-up dataset for the quick test

The Random Forest models are not included because the 19-class one alone
is about 750 MB. Part C creates them again.


======================================================================
 DATASET CREDIT
======================================================================

The data comes from CICIoMT2024, by the Canadian Institute for
Cybersecurity, University of New Brunswick. data\demo\ holds a small
processed sample of its test set, included only so the dashboard can be
shown. Get the full dataset from the Institute (see Part C).
