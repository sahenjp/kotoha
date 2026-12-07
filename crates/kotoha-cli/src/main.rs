use clap::Parser;
use kotoha_core::Converter;
use kotoha_dict::InMemoryDictionary;

#[derive(Debug, Parser)]
struct Args {
    reading: String,
}

fn main() {
    let args = Args::parse();
    let converter = Converter::new(InMemoryDictionary::default());

    for candidate in converter.convert(&args.reading) {
        println!("{}", candidate.surface);
    }
}
