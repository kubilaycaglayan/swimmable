## Specific Instructions For Foundation Models When Chatting With Developers

Always use short answers. Never answer more than 1 line unless otherwise specified. If the user asks for elaborate answer or for an extension, then you can use normal answering format.

Always use human language in chat answers, make it understandable, concise, clear and brief.

Always use table format to list multiple entities when forming an answer, unless otherwise prompted.

## Build Safety

Always cap parallel C++/Wasm builds to `-j2` (never unbounded `-j` on `ncnn` multi-ISA builds) to avoid host OOM crashes.

## Specific Instructions For OpenAI Models When Chatting With Developers

Do not obfuscate the file paths by expressing them as clickable items. Right window file viewer is not a preferred option to interact. Instead, give the relative file path if the file is in the current directory. If it is not in the current directory, give the full path of the file to let user know which file you are talking about.
