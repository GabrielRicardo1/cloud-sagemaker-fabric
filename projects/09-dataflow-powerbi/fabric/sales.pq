// "Dados" query of the Dataflow Gen2 (Power Query advanced editor).
// The spreadsheet sits in a folder on the machine that runs the on-premises data gateway;
// the path below is on the gateway machine, not on the browser's.
// The same steps, in the same order, are in sales_flow.py.
let
    Source = Excel.Workbook(File.Contents("C:\dataflow\Dados_Vendas.xlsx"), null, true),
    Sheet = Source{[Item = "Dados", Kind = "Sheet"]}[Data],
    PromotedHeaders = Table.PromoteHeaders(Sheet, [PromoteAllScalars = true]),
    SelectedColumns = Table.SelectColumns(
        PromotedHeaders,
        {"Categoria", "Produto", "Loja", "Regiao", "Quantidade", "Valor Total"}
    ),
    Trimmed = Table.TransformColumns(
        SelectedColumns,
        {
            {"Categoria", Text.Trim, type text},
            {"Produto", Text.Trim, type text},
            {"Loja", Text.Trim, type text},
            {"Regiao", Text.Trim, type text}
        }
    ),
    Numbers = Table.TransformColumnTypes(
        Trimmed,
        {{"Quantidade", type number}, {"Valor Total", type number}},
        "pt-BR"
    ),
    NoErrors = Table.RemoveRowsWithErrors(Numbers, {"Quantidade", "Valor Total"}),
    ValidRows = Table.SelectRows(
        NoErrors,
        each
            List.NonNullCount({[Categoria], [Produto], [Loja], [Regiao], [Quantidade], [Valor Total]}) = 6
            and [Categoria] <> "" and [Produto] <> "" and [Loja] <> "" and [Regiao] <> ""
            and [Quantidade] > 0
            and Number.Mod([Quantidade], 1) = 0
            and [Valor Total] > 0
    ),
    Typed = Table.TransformColumnTypes(
        ValidRows,
        {{"Quantidade", Int64.Type}, {"Valor Total", Currency.Type}}
    ),
    UnitPrice = Table.AddColumn(
        Typed,
        "Preco Unitario",
        each Number.Round([Valor Total] / [Quantidade], 4),
        Currency.Type
    )
in
    UnitPrice
