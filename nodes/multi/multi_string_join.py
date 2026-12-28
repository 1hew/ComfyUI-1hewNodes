from comfy_api.latest import io

from ...utils._list_inputs import first_input, flatten_list_input


class MultiStringJoin(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1hew_MultiStringJoin",
            display_name="Multi String Join",
            category="1hewNodes/multi",
            is_input_list=True,
            accept_all_inputs=True,
            inputs=[
                io.Boolean.Input("filter_empty_line", default=False),
                io.Boolean.Input("filter_comment", default=False),
                io.String.Input("separator", default="\\n"),
                io.String.Input("input", default=""),
                # string_1 由前端动态端口脚本创建为纯插槽（force_input），
                # 不能再声明成带文本框的普通 String 输入：那会把首个端口变成
                # widget-input，使后续动态追加的 string_N 纯插槽错位到节点顶部。
                io.String.Input("string_1", default="", optional=True, force_input=True),
            ],
            outputs=[io.String.Output(display_name="string")],
        )

    @classmethod
    def _parse_text_with_input(
        cls,
        text,
        input,
        filter_comment=False,
        filter_empty_line=False,
    ):
        safe_input = "" if input is None else str(input)
        parsed = "" if text is None else str(text)
        parsed = parsed.replace("{input}", safe_input)

        lines = parsed.split("\n")
        result = []
        in_block = False
        block_quote = None
        for line in lines:
            original = line
            processed = ""

            if filter_comment:
                i = 0
                while i < len(line):
                    if in_block:
                        end_pos = line.find(block_quote, i)
                        if end_pos != -1:
                            i = end_pos + len(block_quote)
                            in_block = False
                            block_quote = None
                        else:
                            break
                    else:
                        is_triple = (
                            i + 2 < len(line)
                            and (
                                line[i : i + 3] == '"""'
                                or line[i : i + 3] == "'''"
                            )
                        )
                        if is_triple:
                            block_quote = line[i : i + 3]
                            end_pos = line.find(block_quote, i + 3)
                            if end_pos != -1:
                                i = end_pos + 3
                            else:
                                in_block = True
                                break
                        elif line[i] == '#':
                            break
                        else:
                            processed += line[i]
                            i += 1
            else:
                processed = original

            if not in_block:
                processed = processed.rstrip()
                if filter_comment:
                    starts_with_comment = original.lstrip().startswith('#')
                    became_empty_by_filter = (
                        processed.strip() == ""
                        and original.strip() != ""
                        and (
                            '#' in original
                            or original.strip().startswith('"""')
                            or original.strip().startswith("'''")
                        )
                    )
                    if starts_with_comment or became_empty_by_filter:
                        continue

                if filter_empty_line:
                    if processed.strip():
                        result.append(processed)
                else:
                    result.append(processed)

        final_text = "\n".join(result)
        return "" if not final_text.strip() else final_text

    @classmethod
    async def execute(
        cls,
        filter_empty_line=None,
        filter_comment=None,
        separator=None,
        input=None,
        **kwargs,
    ) -> io.NodeOutput:
        filter_empty_line = bool(first_input(filter_empty_line, False))
        filter_comment = bool(first_input(filter_comment, False))
        input = first_input(input, "")
        separator = first_input(separator, "\\n")
        sep = "" if separator is None else str(separator)
        sep = (
            sep.replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\r", "\r")
        )

        ordered = []
        for k in kwargs.keys():
            if k.startswith("string_"):
                suf = k[len("string_") :]
                if suf.isdigit():
                    ordered.append((int(suf), k))
        ordered.sort(key=lambda x: x[0])

        parts = []
        for _, key in ordered:
            for val in flatten_list_input(kwargs.get(key)):
                parsed = cls._parse_text_with_input(
                    val,
                    input,
                    filter_comment,
                    filter_empty_line,
                )
                if parsed.strip():
                    parts.append(parsed)

        result = sep.join(parts)
        safe_input = "" if input is None else str(input)
        result = result.replace("{input}", safe_input)
        return io.NodeOutput(str(result))
