%% sn-jnl.cls — Minimal Springer Nature Journal Class for Submission
%% This is a simplified wrapper for submission purposes.
%% Replace with the official sn-jnl.cls from Springer Nature for final production.

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{sn-jnl}[2024/01/01 v1.0 Minimal Springer Nature Journal Class]

%% Load base article class with sensible defaults
\LoadClass[12pt,a4paper]{article}

%% Required packages
\RequirePackage[utf8]{inputenc}
\RequirePackage{amsmath,amssymb,amsthm}
\RequirePackage{graphicx}
\RequirePackage{hyperref}
\RequirePackage{booktabs}
\RequirePackage{geometry}
\RequirePackage{xcolor}
\RequirePackage{enumitem}
\RequirePackage{tikz}
\RequirePackage[linesnumbered,ruled,vlined]{algorithm2e}
\RequirePackage[authoryear]{natbib}
\geometry{margin=1in}

%% --- Springer-style author/affiliation commands ---
\newcommand{\corrauth}[2]{}

%% \affil[num]{text} — just ignores (affiliations handled in \author)
\newcommand{\affil}[2][]{}

%% --- Keywords ---
\newcommand{\keywords}[1]{%
  \vspace{1em}
  \noindent\textbf{Keywords:} #1%
  \vspace{1em}
}

%% --- Acknowledgements environment ---
\newenvironment{acknowledgements}{%
  \section*{Acknowledgements}
}{%
  \par
}

%% --- Section formatting ---
\renewcommand{\thesection}{\arabic{section}}
\renewcommand{\thesubsection}{\thesection.\arabic{subsection}}
\renewcommand{\thesubsubsection}{\thesubsection.\arabic{subsubsection}}

\endinput
