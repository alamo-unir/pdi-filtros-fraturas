# Não parar no prompt "?" em caso de erro: reporta e encerra.
$pdflatex = 'pdflatex -interaction=nonstopmode -halt-on-error -file-line-error %O %S';
$pdf_mode = 1;
